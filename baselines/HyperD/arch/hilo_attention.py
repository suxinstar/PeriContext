import torch
import torch.nn as nn
import torch.nn.functional as F


def drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Stochastic Depth: drop the entire residual path with probability drop_prob."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    mask = x.new_empty(1).bernoulli_(keep_prob)
    return x.div(keep_prob) * mask


class HiLoAttention(nn.Module):
    """
    HiLo Attention for periodic embedding tensors of shape (L, N).

    Lo-Fi branch: global self-attention on an average-pooled (downsampled)
        sequence, capturing long-range macro trends with reduced complexity.
    Hi-Fi branch: local window self-attention, capturing fine-grained temporal
        periodicities within each small window.

    Both branches are concatenated and projected back to N dimensions with a
    residual connection and LayerNorm.
    """

    def __init__(
        self,
        num_nodes: int,
        lo_ratio: int = 4,
        win_size: int = 4,
        dropout: float = 0.3,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        self.lo_ratio = lo_ratio
        self.win_size = win_size
        self.scale = num_nodes ** -0.5

        self.q_lo = nn.Linear(num_nodes, num_nodes, bias=False)
        self.k_lo = nn.Linear(num_nodes, num_nodes, bias=False)
        self.v_lo = nn.Linear(num_nodes, num_nodes, bias=False)

        self.q_hi = nn.Linear(num_nodes, num_nodes, bias=False)
        self.k_hi = nn.Linear(num_nodes, num_nodes, bias=False)
        self.v_hi = nn.Linear(num_nodes, num_nodes, bias=False)

        self.proj = nn.Linear(2 * num_nodes, num_nodes)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_nodes)
        self.drop_path_rate = drop_path_rate

    # ------------------------------------------------------------------
    def _lo_attn(self, x: torch.Tensor) -> torch.Tensor:
        """Global attention on downsampled sequence.  x: (L, N) → (L, N)"""
        L, N = x.shape
        Ls = max(L // self.lo_ratio, 1)

        # Downsample along L: (L, N) → (Ls, N)
        x_down = F.adaptive_avg_pool1d(
            x.T.unsqueeze(0), Ls          # (1, N, L) → (1, N, Ls)
        ).squeeze(0).T                    # (Ls, N)

        Q = self.q_lo(x_down)            # (Ls, N)
        K = self.k_lo(x_down)            # (Ls, N)
        V = self.v_lo(x_down)            # (Ls, N)

        attn = F.softmax(Q @ K.T * self.scale, dim=-1)   # (Ls, Ls)
        out_down = self.drop(attn) @ V                   # (Ls, N)

        # Upsample back to L
        out = F.interpolate(
            out_down.T.unsqueeze(0),      # (1, N, Ls)
            size=L,
            mode='linear',
            align_corners=False,
        ).squeeze(0).T                    # (L, N)
        return out

    # ------------------------------------------------------------------
    def _hi_attn(self, x: torch.Tensor) -> torch.Tensor:
        """Local window attention.  x: (L, N) → (L, N)"""
        L, N = x.shape
        w = self.win_size

        pad = (w - L % w) % w
        if pad > 0:
            x_p = F.pad(
                x.unsqueeze(0).unsqueeze(0),   # (1, 1, L, N)
                (0, 0, 0, pad),                # pad L dim on the right
            ).squeeze(0).squeeze(0)            # (L+pad, N)
        else:
            x_p = x
        Lp = x_p.shape[0]
        nW = Lp // w

        x_win = x_p.view(nW, w, N)      # (nW, w, N)
        Q = self.q_hi(x_win)            # (nW, w, N)
        K = self.k_hi(x_win)            # (nW, w, N)
        V = self.v_hi(x_win)            # (nW, w, N)

        attn = F.softmax(
            Q @ K.transpose(-2, -1) * self.scale, dim=-1   # (nW, w, w)
        )
        out_win = self.drop(attn) @ V    # (nW, w, N)
        out = out_win.reshape(Lp, N)[:L]  # (L, N)
        return out

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (L, N)
        out_lo = self._lo_attn(x)                              # (L, N)
        out_hi = self._hi_attn(x)                              # (L, N)
        out = self.proj(torch.cat([out_lo, out_hi], dim=-1))   # (L, N)
        out = drop_path(out, self.drop_path_rate, self.training)
        return self.norm(out + x)
