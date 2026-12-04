import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .coordinate_attention import CoordinateAttention
from .hilo_attention import HiLoAttention


class HCEPeriodicPattern(nn.Module):
    """
    HiLo-Coordinate Encoder (HCE) for hybrid periodic pattern modeling.

    Data flow for the learnable period embedding P ∈ R^{period_len × N}:

        P  ──► CoordinateAttention ──► P_coord
                                            │
                                           GCN (adj + linear + relu) ──► H_spatial
                                                                                │
                                                                       HiLoAttention
                                                                         ├─ Lo-Fi (global trend)
                                                                         └─ Hi-Fi (local detail)
                                                                                │
                                                                            S^out

    Replaces ``Hybrid_Periodic_Pattern`` in HyperD.
    """

    def __init__(
        self,
        period_len: int,
        num_nodes: int,
        adj: torch.Tensor,
        init_npy_path: str,
        lo_ratio: int = 8,
        win_size: int = 2,
    ):
        super().__init__()
        self.period_len = period_len
        self.num_nodes = num_nodes
        self.A = adj

        self.coord_attn = CoordinateAttention(num_nodes)
        self.linear1 = nn.Linear(num_nodes, num_nodes)
        self.hilo = HiLoAttention(num_nodes, lo_ratio=lo_ratio, win_size=win_size)

        self._init_cycle(init_npy_path)

    def _init_cycle(self, init_npy_path: str):
        init_data = np.load(init_npy_path)
        assert init_data.shape == (self.period_len, self.num_nodes), (
            f"Expected shape {(self.period_len, self.num_nodes)}, got {init_data.shape}"
        )
        self.data = nn.Parameter(
            torch.from_numpy(init_data).float(), requires_grad=True
        )

    def forward(self, index: torch.Tensor, length: int) -> torch.Tensor:
        gather_index = (
            index.view(-1, 1)
            + torch.arange(length, device=index.device).view(1, -1)
        ) % self.period_len                                # (B, length)

        data = self.data                                   # (period_len, N)

        # 1. Coordinate Attention — position-aware weighting
        data = self.coord_attn(data)                       # (period_len, N)

        # 2. GCN — graph topology spatial relations
        data = torch.einsum('ln,nv->lv', data, self.A.to(data.device))
        data = F.relu(self.linear1(data))                  # (period_len, N)

        # 3. HiLo Attention — lo-fi global trend + hi-fi local detail
        data = self.hilo(data)                             # (period_len, N)

        return data[gather_index.long()]                   # (B, length, N)
