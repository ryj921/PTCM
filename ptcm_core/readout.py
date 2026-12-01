import torch
from torch import nn
from torch.nn import functional as F


def rms(x):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class LocalContext(nn.Module):
    """Depthwise context residual used by the pretrained citation model."""

    def __init__(self, channels, width):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, width, padding=width // 2, groups=channels, bias=False)

    def forward(self, context):
        return self.conv(context.transpose(1, 2)).transpose(1, 2)


class MiddleReadout(nn.Module):
    """Compute the feature-wise memory residual at an intermediate layer."""

    def __init__(self, memory_dim, hidden_dim, rank, local_width=None):
        super().__init__()
        self.memory_down = nn.Linear(memory_dim, rank, bias=False)
        self.context_down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        self.gate_memory = nn.Linear(memory_dim, 1, bias=False)
        self.gate_context = nn.Linear(hidden_dim, 1, bias=False)
        self.gate_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.local_context = LocalContext(rank, local_width) if local_width is not None else None

    def forward(self, memory, hidden, valid):
        """Return an FP32 residual for memory [B,T,M], hidden [B,T,H], and mask [B,T]."""
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            memory = rms(memory.float())
            hidden = rms(hidden.float())
            context = self.context_down(hidden)
            if self.local_context is not None:
                context = context + self.local_context(context)
            features = F.silu(self.memory_down(memory)) * torch.tanh(context)
            gate = torch.sigmoid(self.gate_memory(memory) + self.gate_context(hidden) + self.gate_bias)
            return self.up(features) * gate * valid.unsqueeze(-1)
