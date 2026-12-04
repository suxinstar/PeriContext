"""
Kaleido-Dual residual-trajectory geometry loss for HyperD
=========================================================
This fuses the **Kaleido** idea (Yang et al., TKDE 2026 — *Learning Residual
Trajectory Geometry for Multi-Step Forecasting*) with HyperD's existing
**Dual-View Alignment** loss.

Background — the two pieces being combined
------------------------------------------
HyperD already supervises the model through ``dual_view_loss``: the target is
split by a soft FFT mask into a **low-frequency periodic view** (matched by the
daily/weekly branch ``S_out``) and a **high-frequency residual view** (matched
by the STFE branch ``residual_out``), each aligned point-wise with smooth_l1.

Kaleido's thesis is that a multi-step error should *not* be measured as
independent per-horizon points. Instead it learns *how the residual trajectory
should be measured*, via three instance-conditioned operators on the residual
``e = y_true - y_pred``:

    L_geom = lambda_delta || S^{1/2} F B e ||^2   (propagation / correction view)
           + lambda_e     || S^{1/2} F e   ||^2   (raw spectral view)

  * **B_phi  (correction / propagation):**  (B e)_h = e_h - phi_h * e_{h-1}.
    A bounded AR(1) whitening across the horizon. If the residual error
    propagates step-to-step (today's miss predicts tomorrow's miss), B removes
    that predictable part and penalises only the *innovation*. This is the
    "residual + correction" formula.
  * **F  (coordinate basis):**  a fixed orthonormal DCT-II basis [P, K]. Errors
    are measured in frequency-of-horizon coordinates, not raw time steps.
  * **S  (spectral precision):**  positive per-coordinate weights, instance
    conditioned, so the loss can emphasise the coordinates that matter for this
    particular window.

The fusion (what is novel here)
-------------------------------
Rather than re-applying Kaleido to the *final* prediction ``y`` (that is exactly
what the PCKP experiment did, and it gave no gain — the periodic branch's smooth
low-freq error swamps the geometry), we apply the Kaleido geometry **only to the
Dual-View residual view**:

    e_res = residual_teacher - residual_out          # high-freq view error

This is the part of the signal where AR(1) innovation / spectral structure is
the natural object, and where HyperD's STFE branch does the hard work. The
periodic view keeps its plain smooth_l1 alignment untouched.

Integration discipline (same as the other HyperD aux losses)
-------------------------------------------------------------
  * train-only + warmup-ramped (baseline protected at epoch 0);
  * computed in the NORMALISED scale (residuals ~N(0,1)), where the small
    prop/sp weights are calibrated;
  * the point objective stays the runner's masked_mae — this term carries NO
    point anchor, it only adds trajectory geometry;
  * the geometry network observes only the history ``x`` and the **stop-grad**
    residual prediction, never the target, when building phi / S;
  * its parameters are sub-modules of HyperD, so they enter ``model.parameters()``
    and are optimised by the runner's optimizer alongside the backbone.

Shapes: residual_out / residual_teacher [B, P, N]; x [B, L, N] -> scalar loss.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def dct_basis(horizon: int, rank: Optional[int] = None) -> torch.Tensor:
    """Orthonormal DCT-II basis with shape [H, K] (K <= H)."""
    H = int(horizon)
    K = H if rank is None else min(int(rank), H)
    h = torch.arange(H, dtype=torch.float32).view(H, 1)
    k = torch.arange(K, dtype=torch.float32).view(1, K)
    basis = torch.cos(math.pi * (h + 0.5) * k / H)
    basis[:, 0] = basis[:, 0] / math.sqrt(2.0)
    basis = basis * math.sqrt(2.0 / H)
    q, _ = torch.linalg.qr(basis, mode="reduced")
    return q[:, :K].contiguous()


class KaleidoDualLoss(nn.Module):
    """Kaleido residual-trajectory geometry applied to the Dual-View residual.

    Lightweight, node-shared geometry: phi / S are generated per-sample (shared
    across nodes) from a node-pooled descriptor of the history and the stop-grad
    residual prediction. Keeps the parameter count tiny (a few k), in line with
    HyperD's "small, baseline-protected" philosophy — unlike the 87k PR-Gate.

    Args:
        seq_len:   history length L (encoder input).
        pred_len:  horizon P.
        rank:      number of DCT coordinates K (default = P).
        z_dim:     descriptor width.
        hidden:    encoder hidden width.
        prop_weight: lambda_delta on the B-correction (propagation) view.
        sp_weight:   lambda_e on the raw spectral view.
        phi_max:   AR(1) coefficient bound.
        s_min/s_max: precision range.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        rank: Optional[int] = None,
        z_dim: int = 32,
        hidden: int = 64,
        prop_weight: float = 0.10,
        sp_weight: float = 0.05,
        phi_max: float = 0.98,
        s_min: float = 0.05,
        s_max: float = 4.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.L = int(seq_len)
        self.H = int(pred_len)
        self.K = self.H if rank is None else min(int(rank), self.H)
        self.prop_weight = float(prop_weight)
        self.sp_weight = float(sp_weight)
        self.phi_max = float(phi_max)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.eps = float(eps)

        # Fixed DCT residual coordinate basis F [H, K].
        self.register_buffer("F_basis", dct_basis(self.H, self.K), persistent=True)

        # Geometry encoder: node-pooled history (L) + node-pooled stop-grad
        # residual prediction (H) -> sample descriptor z.
        self.encoder = nn.Sequential(
            nn.Linear(self.L + self.H, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

        # B head: z -> propagation coefficients phi_2..phi_H.
        self.phi_head = nn.Linear(z_dim, max(1, self.H - 1))
        # S head: z -> precision logits over K coordinates.
        self.s_head = nn.Linear(z_dim, self.K)

        # Zero-init the heads: phi -> phi_max/2, S -> uniform midpoint at start;
        # combined with the warmup ramp in the arch the term starts negligible
        # and grows smoothly, never destabilising the verified baseline.
        nn.init.zeros_(self.phi_head.weight)
        nn.init.zeros_(self.phi_head.bias)
        nn.init.zeros_(self.s_head.weight)
        nn.init.zeros_(self.s_head.bias)
        nn.init.xavier_uniform_(self.encoder[0].weight, gain=0.1)
        nn.init.zeros_(self.encoder[0].bias)

    def _descriptor(self, x: torch.Tensor, residual_pred: torch.Tensor) -> torch.Tensor:
        """Build the per-sample node-pooled descriptor z. [B, z_dim]."""
        xg = x.mean(dim=2)                       # [B, L]
        rg = residual_pred.mean(dim=2)           # [B, H]  (already detached)
        feat = torch.cat([xg, rg], dim=-1)       # [B, L+H]
        return self.encoder(feat)

    def _apply_B(self, e: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """(B e)_h = e_h - phi_h * e_{h-1}, AR(1) whitening across horizon."""
        if self.H <= 1:
            return e
        first = e[:, :1, :]
        rest = e[:, 1:, :] - phi * e[:, :-1, :]
        return torch.cat([first, rest], dim=1)

    def _structured_energy(self, traj: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """||S^{1/2} F traj||^2 over low-rank DCT coords, trace-normalised."""
        # F_basis [H, K], traj [B, H, N] -> coeff [B, K, N]
        coeff = torch.einsum("hk,bhn->bkn", self.F_basis.to(traj.dtype), traj)
        weighted = s.unsqueeze(-1) * coeff.pow(2)        # [B, K, N]
        energy = weighted.sum(dim=1)                     # [B, N]
        trace = s.sum(dim=1, keepdim=True).clamp_min(self.eps)  # [B, 1]
        return (energy / trace).mean()

    def forward(
        self,
        residual_out: torch.Tensor,
        residual_teacher: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            residual_out:     STFE residual prediction [B, P, N].
            residual_teacher: high-freq view of the target [B, P, N].
            x:                normalised history window [B, L, N].
        Returns:
            scalar geometry loss on the residual-view error.
        """
        e = residual_teacher - residual_out              # [B, P, N]

        z = self._descriptor(x, residual_out.detach())
        phi = (self.phi_max * torch.sigmoid(self.phi_head(z))).unsqueeze(-1)  # [B,P-1,1]

        raw_s = self.s_head(z)
        s = self.s_min + (self.s_max - self.s_min) * torch.sigmoid(raw_s)     # [B, K]
        s = s / s.mean(dim=1, keepdim=True).clamp_min(self.eps)

        be = self._apply_B(e, phi)
        prop = self._structured_energy(be, s)            # propagation / correction view
        sp = self._structured_energy(e, s)               # raw spectral view
        return self.prop_weight * prop + self.sp_weight * sp
