import torch

from .STFE import stfe
from .hyperd_ablation_base import HyperDAblationBase


class STFEWoMSCTriplet(stfe):
    def __init__(self, num_nodes, seq_len, pred_len, embed_size, hidden_size, fc_hidden_size):
        super().__init__(
            num_nodes,
            seq_len,
            pred_len,
            embed_size,
            hidden_size,
            fc_hidden_size,
            use_cot_branch=True,
            cot_kernel_size=3,
        )

    def forward(self, x):
        B, T, N = x.shape
        x_emb = self.tokenEmb(x)
        bias = x_emb

        fft_out = self.C_MLP_s(x_emb)
        fft_out = self.C_MLP_t(fft_out)
        out = fft_out + bias

        if self.use_cot_branch and self.cot_branch is not None:
            att_in = x_emb.permute(0, 3, 1, 2).contiguous()
            cot_out = self.cot_branch(att_in).permute(0, 2, 3, 1)
            out = out + torch.tanh(self.cot_scale) * cot_out

        return self.fc(out.transpose(1, 2).reshape(B, N, -1)).permute(0, 2, 1)


class HyperDWoMSCTriplet(HyperDAblationBase):
    def __init__(self, **model_args):
        super().__init__(**model_args)
        self.stfe = STFEWoMSCTriplet(
            self.num_nodes,
            self.seq_len,
            self.pred_len,
            self.embed_size,
            self.hidden_size,
            self.fc_hidden_size,
        )

