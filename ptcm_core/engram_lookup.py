"""Suffix n-gram lookup in trainable memory tables (Section III-B)."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class EngramLookupOutput:
    memory: torch.Tensor       # [batch, tokens, memory_dim]
    valid_mask: torch.Tensor   # [batch, tokens, ngram_orders, hash_heads]


class EngramLookup(nn.Module):
    """Hash token suffixes and concatenate the embeddings by order and head."""

    def __init__(
        self,
        ngram_orders: Sequence[int],
        num_hash_heads: int,
        memory_dim: int,
        slots_per_head: Mapping[int, int],
        *,
        hash_seed: int,
    ) -> None:
        super().__init__()
        self.ngram_orders = sorted(set(ngram_orders))
        if not self.ngram_orders or self.ngram_orders[0] < 1:
            raise ValueError("Provide at least one positive n-gram order.")
        if num_hash_heads < 1:
            raise ValueError("Each n-gram order needs at least one hash head.")

        branch_count = len(self.ngram_orders) * num_hash_heads
        if memory_dim < 1 or memory_dim % branch_count:
            raise ValueError("The memory dimension must be positive and divisible by the number of branches.")

        self.num_hash_heads = num_hash_heads
        self.memory_dim = memory_dim
        head_dim = memory_dim // branch_count
        self.tables = nn.ModuleDict()
        generator = torch.Generator(device="cpu").manual_seed(hash_seed)

        for order in self.ngram_orders:
            slot_count = slots_per_head[order]
            if slot_count < 1:
                raise ValueError(f"Order {order} needs at least one slot per head.")
            for head in range(num_hash_heads):
                name = f"n{order}_h{head}"
                self.tables[name] = nn.Embedding(slot_count, head_dim, dtype=torch.float32)
                # Each branch has its own fixed integer hash coefficients.
                for coefficient in ("a", "b", "c"):
                    values = torch.randint(
                        10_007, 2_147_483_647, (order,),
                        generator=generator, dtype=torch.long, device="cpu",
                    )
                    self.register_buffer(f"hash_{coefficient}_{name}", values, persistent=False)

    def _hash_windows(self, windows: torch.Tensor, name: str, slot_count: int) -> torch.Tensor:
        a = getattr(self, f"hash_a_{name}")
        b = getattr(self, f"hash_b_{name}")
        c = getattr(self, f"hash_c_{name}")
        slots = torch.zeros(windows.shape[:-1], dtype=torch.long, device=windows.device)
        for offset in range(windows.size(-1)):
            token = windows[..., offset] + 1
            mixed = token * b[offset] + c[offset]
            slots = torch.remainder(torch.bitwise_xor(slots * a[offset], mixed), slot_count)
        return slots

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> EngramLookupOutput:
        """Read one memory vector per token using complete suffix windows."""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("Expected input IDs with shape [batch, tokens] and at least one token.")
        token_ids = input_ids.long()
        if attention_mask is None:
            attention_mask = torch.ones_like(token_ids, dtype=torch.bool)
        elif attention_mask.shape != token_ids.shape:
            raise ValueError("The binary attention mask must match the input ID shape.")
        token_mask = attention_mask.to(device=token_ids.device, dtype=torch.bool)

        chunks = []
        validity_by_order = []
        for order in self.ngram_orders:
            # Left padding aligns each window with its final token.
            ids = F.pad(token_ids, (order - 1, 0))
            mask = F.pad(token_mask, (order - 1, 0))
            windows = ids.unfold(dimension=1, size=order, step=1)
            complete = mask.unfold(dimension=1, size=order, step=1).all(dim=-1)

            for head in range(self.num_hash_heads):
                name = f"n{order}_h{head}"
                table = self.tables[name]
                slots = self._hash_windows(windows, name, table.num_embeddings)
                chunks.append(table(slots) * complete.unsqueeze(-1))

            validity_by_order.append(complete.unsqueeze(-1).expand(-1, -1, self.num_hash_heads))

        return EngramLookupOutput(
            memory=torch.cat(chunks, dim=-1),
            valid_mask=torch.stack(validity_by_order, dim=-2),
        )
