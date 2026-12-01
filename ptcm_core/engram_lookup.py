from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EngramLookupOutput:
    memory: torch.Tensor                 # [B, T, d_mem]
    valid_mask: torch.Tensor             # [B, T, num_orders, num_hash_heads]


class EngramLookup(nn.Module):
    """Hash token suffixes and concatenate the retrieved embeddings by order and head."""

    def __init__(
        self,
        ngram_orders: List[int],
        num_hash_heads: int,
        d_mem: int,
        memory_slots_per_head: Dict[int, int],
        hash_seed: int = 42,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()

        if not ngram_orders:
            raise ValueError("ngram_orders 不能为空")
        if num_hash_heads <= 0:
            raise ValueError("num_hash_heads 必须 > 0")
        if d_mem <= 0:
            raise ValueError("d_mem 必须 > 0")

        self.ngram_orders = sorted({int(x) for x in ngram_orders})
        self.num_hash_heads = int(num_hash_heads)
        self.d_mem = int(d_mem)
        self.dtype = dtype

        self.num_orders = len(self.ngram_orders)
        self.num_branches = self.num_orders * self.num_hash_heads
        if self.d_mem % self.num_branches != 0:
            raise ValueError(
                f"d_mem={self.d_mem} 不能被 len(ngram_orders)*num_hash_heads={self.num_branches} 整除。"
            )
        self.head_dim = self.d_mem // self.num_branches

        self.memory_slots_per_head = {n: int(memory_slots_per_head[n]) for n in self.ngram_orders}

        self.tables = nn.ModuleDict()
        g = torch.Generator()
        g.manual_seed(hash_seed)

        for n in self.ngram_orders:
            slot_num = self.memory_slots_per_head[n]
            for h in range(self.num_hash_heads):
                table_key = self._table_key(n, h)
                self.tables[table_key] = nn.Embedding(slot_num, self.head_dim)

                # 每个 (order, head) 独立一套 hash 参数。
                hash_a = torch.randint(10_007, 2_147_483_647, (n,), generator=g, dtype=torch.long)
                hash_b = torch.randint(10_007, 2_147_483_647, (n,), generator=g, dtype=torch.long)
                hash_c = torch.randint(10_007, 2_147_483_647, (n,), generator=g, dtype=torch.long)
                self.register_buffer(f"hash_a_n{n}_h{h}", hash_a, persistent=False)
                self.register_buffer(f"hash_b_n{n}_h{h}", hash_b, persistent=False)
                self.register_buffer(f"hash_c_n{n}_h{h}", hash_c, persistent=False)

        self.to(dtype=self.dtype)

    @staticmethod
    def _table_key(order: int, head_idx: int) -> str:
        return f"n{order}_h{head_idx}"

    def _build_suffix_windows(
        self,
        token_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        order: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        返回：
            windows: [B, T, order]
            valid_mask: [B, T]，只有完整 suffix n-gram 才为 True
        """
        if token_ids.dim() != 2:
            raise ValueError(f"input_ids 维度应为 [B, T]，实际是 {tuple(token_ids.shape)}")

        batch_size, seq_len = token_ids.shape
        device = token_ids.device

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.long)

        padded_ids = F.pad(token_ids, (order - 1, 0), value=0)
        padded_mask = F.pad(attention_mask, (order - 1, 0), value=0)

        windows = padded_ids.unfold(dimension=1, size=order, step=1)       # [B, T, order]
        mask_windows = padded_mask.unfold(dimension=1, size=order, step=1)  # [B, T, order]
        valid_mask = mask_windows.all(dim=-1)
        return windows, valid_mask

    def _hash_windows(
        self,
        windows: torch.Tensor,
        order: int,
        head_idx: int,
        num_slots: int,
    ) -> torch.Tensor:
        """
        轻量确定性 hash。
        实现为 multiplicative + xor 的整型 hash，输出 [B, T] slot ids。
        """
        a = getattr(self, f"hash_a_n{order}_h{head_idx}").to(windows.device)
        b = getattr(self, f"hash_b_n{order}_h{head_idx}").to(windows.device)
        c = getattr(self, f"hash_c_n{order}_h{head_idx}").to(windows.device)

        slot_ids = torch.zeros(windows.shape[:-1], dtype=torch.long, device=windows.device)
        for i in range(order):
            x = windows[..., i].long() + 1
            mixed = x * b[i] + c[i]
            slot_ids = torch.bitwise_xor(slot_ids * a[i], mixed)
            slot_ids = torch.remainder(slot_ids, num_slots)
        return slot_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> EngramLookupOutput:
        token_ids = input_ids.long()
        order_valid_masks: List[torch.Tensor] = []
        memory_chunks: List[torch.Tensor] = []

        for order in self.ngram_orders:
            windows, valid_mask = self._build_suffix_windows(token_ids, attention_mask, order)

            num_slots = self.memory_slots_per_head[order]
            valid_mask_f = valid_mask.unsqueeze(-1)

            for head_idx in range(self.num_hash_heads):
                table_key = self._table_key(order, head_idx)
                table = self.tables[table_key]

                slot_ids = self._hash_windows(windows, order, head_idx, num_slots)
                mem = table(slot_ids)
                mem = mem * valid_mask_f.to(dtype=mem.dtype)

                memory_chunks.append(mem)

            order_valid_masks.append(valid_mask.unsqueeze(-1).expand(-1, -1, self.num_hash_heads))

        return EngramLookupOutput(
            memory=torch.cat(memory_chunks, dim=-1).to(dtype=self.dtype),
            valid_mask=torch.stack(order_valid_masks, dim=-2),
        )
