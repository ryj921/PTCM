from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .engram_lookup import EngramLookup


class SimpleRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_f * rms * self.weight.float()
        return out.to(orig_dtype)


class DepthwiseCausalConv1d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.left_pad = (self.kernel_size - 1) * self.dilation

        self.conv = nn.Conv1d(
            in_channels=self.channels,
            out_channels=self.channels,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            groups=self.channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = F.pad(x, (self.left_pad, 0))
        x = self.conv(x)
        x = x.transpose(1, 2)
        return x


class EngramLayer(nn.Module):
    """Retrieve local memory and apply a gated residual to the hidden states."""

    def __init__(
        self,
        hidden_size: int,
        ngram_orders: list[int],
        num_hash_heads: int,
        d_mem: int,
        memory_slots_per_head: dict[int, int],
        conv_kernel_size: int | None,
    ) -> None:
        super().__init__()

        self.hidden_size = int(hidden_size)
        self.d_mem = int(d_mem)

        self.lookup = EngramLookup(
            ngram_orders=ngram_orders,
            num_hash_heads=num_hash_heads,
            d_mem=d_mem,
            memory_slots_per_head=memory_slots_per_head,
            dtype=torch.float32,
        )

        self.query_norm = SimpleRMSNorm(hidden_size)
        self.key_norm = SimpleRMSNorm(hidden_size)
        self.value_norm = SimpleRMSNorm(hidden_size)

        self.key_proj = nn.Linear(d_mem, hidden_size, bias=False)
        self.value_proj = nn.Linear(d_mem, hidden_size, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        if conv_kernel_size is not None:
            self.conv = DepthwiseCausalConv1d(
                channels=hidden_size,
                kernel_size=conv_kernel_size,
                dilation=3,
            )
        else:
            self.conv = None
        self.to(dtype=torch.float32)

    def _build_position_mask(
        self,
        attention_mask: Optional[torch.Tensor],
        shape: Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        if attention_mask is None:
            return torch.ones(shape, dtype=torch.bool, device=device)
        return attention_mask.to(device=device).bool()

    def _project_value(self, memory: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.value_proj(memory)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hidden_states.dim() != 3:
            raise ValueError(f"hidden_states 维度应为 [B, T, H]，实际是 {tuple(hidden_states.shape)}")

        batch_size, seq_len, hidden_size = hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"hidden_size 不匹配：layer={self.hidden_size}, input={hidden_size}"
            )

        pos_mask = self._build_position_mask(attention_mask, (batch_size, seq_len), hidden_states.device)

        lookup_out = self.lookup(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        memory = lookup_out.memory.to(dtype=hidden_states.dtype)

        key = self.key_proj(memory)
        value = self._project_value(memory, hidden_states)

        valid = lookup_out.valid_mask.any(dim=-1).any(dim=-1) & pos_mask
        query_norm = self.query_norm(hidden_states)
        key_norm = self.key_norm(key)
        gate_logits = (query_norm * key_norm).sum(dim=-1) / math.sqrt(self.hidden_size)
        gate_logits = gate_logits + self.gate_bias.to(device=gate_logits.device, dtype=gate_logits.dtype)
        gate = torch.sigmoid(gate_logits)
        gate = gate * valid.to(dtype=gate.dtype)

        gated_value = gate.unsqueeze(-1) * value
        gated_value = gated_value * pos_mask.unsqueeze(-1).to(dtype=gated_value.dtype)

        if self.conv is not None:
            conv_in = self.value_norm(gated_value)
            conv_out = self.conv(conv_in)
            refined = F.silu(conv_out) + gated_value
        else:
            refined = gated_value

        refined = refined * pos_mask.unsqueeze(-1).to(dtype=refined.dtype)

        return hidden_states + refined, memory, valid
