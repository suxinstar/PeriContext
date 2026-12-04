import torch
import torch.nn as nn
import numpy as np

from .hyperd_ablation_base import HyperDAblationBase


class HybridPeriodicPatternSimple(nn.Module):
    def __init__(self, period_len, num_nodes, init_npy_path):
        super().__init__()
        self.period_len = period_len
        self.num_nodes = num_nodes
        self.init_cycle(init_npy_path)

    def init_cycle(self, init_npy_path=None):
        init_data = np.load(init_npy_path)
        assert init_data.shape == (self.period_len, self.num_nodes), \
            f"Expected shape {(self.period_len, self.num_nodes)}, but got {init_data.shape}"
        self.data = nn.Parameter(torch.from_numpy(init_data).float(), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.period_len
        return self.data[gather_index.long()]


class HyperDWoHPPEnhance(HyperDAblationBase):
    def __init__(self, **model_args):
        super().__init__(**model_args)
        self.daily_emb = HybridPeriodicPatternSimple(self.daily_len, self.num_nodes, self.path_daily)
        self.weekly_emb = HybridPeriodicPatternSimple(self.weekly_len, self.num_nodes, self.path_weekly)

