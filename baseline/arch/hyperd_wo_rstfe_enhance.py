import torch
import torch.nn as nn

from .hyperd_ablation_base import HyperDAblationBase


class SimpleResidualBackbone(nn.Module):
    def __init__(self, seq_len, pred_len, num_nodes, hidden_dim=128):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_nodes = num_nodes
        self.mlp = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len),
        )

    def forward(self, x):
        B, T, N = x.shape
        x = x.transpose(1, 2).reshape(B * N, T)
        y = self.mlp(x)
        return y.view(B, N, self.pred_len).transpose(1, 2)


class HyperDWoRSTFEEnhance(HyperDAblationBase):
    def __init__(self, **model_args):
        super().__init__(**model_args)
        self.stfe = SimpleResidualBackbone(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            num_nodes=self.num_nodes,
            hidden_dim=self.fc_hidden_size,
        )

