import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from argparse import Namespace

from .STFE import stfe
from .attention import SelfAttention
from .loss import dual_view_loss
from .bie import CrossScaleBIE


class HybridPeriodicPatternBase(nn.Module):
    def __init__(self, period_len, num_nodes, adj, init_npy_path):
        super().__init__()
        self.period_len = period_len
        self.num_nodes = num_nodes
        self.A = adj

        self.linear1 = nn.Linear(num_nodes, num_nodes)
        self.linear2 = nn.Linear(2 * num_nodes, num_nodes)

        self.attention_t = SelfAttention(num_nodes)
        self.attention_s = SelfAttention(period_len)

        self.init_cycle(init_npy_path)

    def init_cycle(self, init_npy_path=None):
        init_data = np.load(init_npy_path)
        assert init_data.shape == (self.period_len, self.num_nodes), \
            f"Expected shape {(self.period_len, self.num_nodes)}, but got {init_data.shape}"
        self.data = nn.Parameter(torch.from_numpy(init_data).float(), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.period_len

        data = self.data
        data = torch.einsum('ln,nv->lv', (data, self.A.to(data.device)))
        data = self.linear1(data)
        data = F.relu(data)

        data_t = self.attention_t(data)
        data_s = self.attention_s(data.transpose(0, 1)).transpose(0, 1)

        data = self.linear2(torch.cat([data_t, data_s], dim=-1))
        return data[gather_index.long()]


class HyperDAblationBase(nn.Module):
    def __init__(self, **model_args):
        super().__init__()
        configs = Namespace(**model_args)

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.num_nodes = configs.num_nodes
        self.path_daily = configs.init_path_daily
        self.path_weekly = configs.init_path_weekly
        self.adj = configs.adj
        self.alpha = configs.alpha
        self.F_low = configs.F_low
        self.aux_warmup_epochs = getattr(configs, "aux_warmup_epochs", 5)
        self.embed_size = configs.embed_size
        self.hidden_size = configs.hidden_size
        self.fc_hidden_size = configs.fc_hidden_size
        self.daily_len = configs.time_of_day_size
        self.weekly_len = configs.day_of_week_size * self.daily_len

        self.daily_emb = HybridPeriodicPatternBase(
            period_len=self.daily_len,
            num_nodes=self.num_nodes,
            adj=self.adj,
            init_npy_path=self.path_daily,
        )
        self.weekly_emb = HybridPeriodicPatternBase(
            period_len=self.weekly_len,
            num_nodes=self.num_nodes,
            adj=self.adj,
            init_npy_path=self.path_weekly,
        )

        self.stfe = stfe(
            self.num_nodes,
            self.seq_len,
            self.pred_len,
            self.embed_size,
            self.hidden_size,
            self.fc_hidden_size,
            use_cot_branch=True,
            cot_kernel_size=3,
        )

        self.bie = CrossScaleBIE(self.num_nodes)

    def _aux_scale(self, epoch: int, train: bool) -> float:
        if (not train) or self.alpha <= 0:
            return float(self.alpha)
        warmup_epochs = max(1, int(self.aux_warmup_epochs))
        progress = min(max(epoch + 1, 0) / warmup_epochs, 1.0)
        return float(self.alpha) * progress

    def build_periodic_input(self, index_daily, index_weekly):
        S_D_in = self.daily_emb(index_daily, self.seq_len)
        S_W_in = self.weekly_emb(index_weekly, self.seq_len)

        x_int_in = (S_D_in + S_W_in) * 0.5
        S_D_in, S_W_in, _ = self.bie(S_D_in, S_W_in, x_int_in)
        S_in = S_D_in + S_W_in
        return S_D_in, S_W_in, S_in

    def build_periodic_output(self, index_daily, index_weekly):
        S_D_out = self.daily_emb((index_daily + self.seq_len) % self.daily_len, self.pred_len)
        S_W_out = self.weekly_emb((index_weekly + self.seq_len) % self.weekly_len, self.pred_len)

        x_int_out = (S_D_out + S_W_out) * 0.5
        S_D_out, S_W_out, _ = self.bie(S_D_out, S_W_out, x_int_out)
        S_out = S_D_out + S_W_out
        return S_D_out, S_W_out, S_out

    def compute_aux_loss(self, target, S_D_out, S_W_out, residual_out, epoch, train):
        loss_periodic, loss_residual = dual_view_loss(target, S_D_out, S_W_out, residual_out, self.F_low)
        return (loss_periodic + loss_residual) * self._aux_scale(epoch, train)

    def forward(self, history_data, future_data, batch_seen, epoch, train, **kwargs):
        x = history_data[..., 0]

        index_daily = history_data[..., 1] * self.daily_len
        index_daily = index_daily[:, -1, 0]

        index_weekly = history_data[..., 1] * self.daily_len + history_data[..., 2] * self.weekly_len
        index_weekly = index_weekly[:, -1, 0]

        _, _, S_in = self.build_periodic_input(index_daily, index_weekly)

        residual_in = x - S_in
        residual_out = self.stfe(residual_in)

        S_D_out, S_W_out, S_out = self.build_periodic_output(index_daily, index_weekly)

        y = residual_out + S_out
        target = future_data[..., 0]
        aux_loss = self.compute_aux_loss(target, S_D_out, S_W_out, residual_out, epoch, train)

        return {
            "prediction": y.unsqueeze(-1),
            "dual_view_loss": aux_loss,
        }
