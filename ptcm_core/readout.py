"""Intermediate feature-wise readout from shared memory (Section III-D)."""

import torch
from torch import nn
from torch.nn import functional as F


def _rms_normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.0e-6)


class MiddleReadout(nn.Module):
    """Adapt the retrieved memory to the intermediate backbone hidden state."""

    def __init__(
        self,
        memory_dim: int,
        hidden_dim: int,
        rank: int,
        *,
        gate_bias_init: float,
    ) -> None:
        super().__init__()
        self.memory_down = nn.Linear(memory_dim, rank, bias=False, dtype=torch.float32)
        self.context_down = nn.Linear(hidden_dim, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, hidden_dim, bias=False, dtype=torch.float32)
        self.gate_memory = nn.Linear(memory_dim, 1, bias=False, dtype=torch.float32)
        self.gate_context = nn.Linear(hidden_dim, 1, bias=False, dtype=torch.float32)
        self.gate_bias = nn.Parameter(torch.tensor(gate_bias_init, dtype=torch.float32))

    def forward(
        self,
        memory: torch.Tensor,
        hidden_states: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return the FP32 residual at the intermediate layer."""
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            memory_norm = _rms_normalize(memory.float())
            context_norm = _rms_normalize(hidden_states.float())

            features = F.silu(self.memory_down(memory_norm))
            context = torch.tanh(self.context_down(context_norm))
            value = self.up(features * context)

            score = self.gate_memory(memory_norm) + self.gate_context(context_norm) + self.gate_bias
            gate = torch.sigmoid(score)
            return value * gate * valid.unsqueeze(-1)
