"""Shallow injection from locally retrieved memory (Section III-C)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .engram_lookup import EngramLookup


class SimpleRMSNorm(nn.Module):
    """RMS normalization with a learned scale for the shallow path."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inverse_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.0e-6)
        return x * inverse_rms * self.weight


class DepthwiseCausalConv1d(nn.Module):
    """Optional sequence operator over the shallow path's gated values."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels, channels, kernel_size,
            dilation=dilation, groups=channels, dtype=torch.float32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded = F.pad(x.transpose(1, 2), (self.left_pad, 0))
        return self.conv(padded).transpose(1, 2)


class EngramLayer(nn.Module):
    """Read local memory and use a scalar gate to inject a shallow residual."""

    def __init__(
        self,
        hidden_size: int,
        lookup: EngramLookup,
        *,
        gate_bias_init: float,
        conv: DepthwiseCausalConv1d | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.lookup = lookup
        self.query_norm = SimpleRMSNorm(hidden_size)
        self.key_norm = SimpleRMSNorm(hidden_size)
        self.value_norm = SimpleRMSNorm(hidden_size) if conv is not None else None
        self.key_proj = nn.Linear(lookup.memory_dim, hidden_size, bias=False, dtype=torch.float32)
        self.value_proj = nn.Linear(lookup.memory_dim, hidden_size, bias=False, dtype=torch.float32)
        self.gate_bias = nn.Parameter(torch.tensor(gate_bias_init, dtype=torch.float32))
        self.conv = conv

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the updated hidden states, the raw memory, and its validity mask."""
        if hidden_states.shape != (*input_ids.shape, self.hidden_size):
            raise ValueError("Expected shallow hidden states with shape [batch, tokens, hidden_size].")

        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            hidden = hidden_states.float()
            lookup = self.lookup(input_ids, attention_mask)
            memory = lookup.memory
            valid = lookup.valid_mask.any(dim=(-2, -1))

            query = self.query_norm(hidden)
            key = self.key_norm(self.key_proj(memory))
            value = self.value_proj(memory)
            score = (query * key).sum(dim=-1) / math.sqrt(self.hidden_size)
            gate = torch.sigmoid(score + self.gate_bias) * valid
            delta = gate.unsqueeze(-1) * value

            if self.conv is not None:
                delta = delta + F.silu(self.conv(self.value_norm(delta)))
            if attention_mask is not None:
                token_mask = attention_mask.to(device=hidden.device, dtype=torch.bool)
                delta = delta * token_mask.unsqueeze(-1)

            updated = (hidden + delta).to(hidden_states.dtype)
        return updated, memory, valid
