"""Standalone PEMS-oriented PCKP loss.

This file is intentionally self-contained. It only depends on PyTorch and can
be copied into a traffic forecasting project without importing this repository.

Default preset: ``pems_dct``. In our PEMS03/04/08 experiments this was the most
frequently validation-selected PCKP configuration.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _dct_basis(length: int, rank: Optional[int], device: torch.device, dtype: torch.dtype) -> Tensor:
    """Orthonormal DCT-II basis with shape [length, rank]."""
    k = length if rank is None else min(int(rank), length)
    h = torch.arange(length, device=device, dtype=dtype).view(-1, 1)
    freq = torch.arange(k, device=device, dtype=dtype).view(1, -1)
    basis = torch.cos(math.pi / float(length) * (h + 0.5) * freq)
    if k > 0:
        basis[:, 0] *= math.sqrt(1.0 / float(length))
    if k > 1:
        basis[:, 1:] *= math.sqrt(2.0 / float(length))
    return basis


def _point_loss(pred: Tensor, target: Tensor, loss_type: str = "mse", huber_delta: float = 1.0) -> Tensor:
    loss_type = loss_type.lower()
    if loss_type == "mae":
        return F.l1_loss(pred, target)
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=huber_delta)
    return F.mse_loss(pred, target)


class _PatternEncoder(nn.Module):
    """Leakage-safe pattern encoder from history and stop-gradient prediction."""

    def __init__(
        self,
        z_dim: int = 32,
        hidden: int = 96,
        recent_k: int = 48,
        stopgrad_yhat: bool = True,
    ) -> None:
        super().__init__()
        self.recent_k = int(recent_k)
        self.stopgrad_yhat = bool(stopgrad_yhat)
        # x summary: 8 dims, prediction summary: 8 dims.
        self.net = nn.Sequential(
            nn.Linear(16, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    @staticmethod
    def _summary(seq: Tensor) -> Tensor:
        # seq: [B, T, D]
        mean_t = seq.mean(dim=1)
        first = seq[:, 0]
        last = seq[:, -1]
        diff = seq[:, 1:] - seq[:, :-1] if seq.shape[1] > 1 else torch.zeros_like(seq[:, :1])

        # Aggregate over feature/node dimension to keep the encoder channel-size agnostic.
        mean = seq.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        std = seq.std(dim=(1, 2), unbiased=False, keepdim=False).unsqueeze(1)
        min_v = seq.amin(dim=(1, 2), keepdim=False).unsqueeze(1)
        max_v = seq.amax(dim=(1, 2), keepdim=False).unsqueeze(1)
        first_m = first.mean(dim=1, keepdim=True)
        last_m = last.mean(dim=1, keepdim=True)
        slope = (last - first).mean(dim=1, keepdim=True)
        rough = diff.abs().mean(dim=(1, 2), keepdim=False).unsqueeze(1)
        spread = mean_t.std(dim=1, unbiased=False, keepdim=True)
        # Keep 8 compact statistics. spread replaces max-min when scale is already normalized.
        return torch.cat([mean, std, min_v, max_v, first_m, last_m, slope, rough + 0.1 * spread], dim=1)

    def forward(self, history_btd: Tensor, pred_bhd: Tensor) -> Tensor:
        recent = history_btd[:, -min(self.recent_k, history_btd.shape[1]) :]
        pred_context = pred_bhd.detach() if self.stopgrad_yhat else pred_bhd
        return self.net(torch.cat([self._summary(recent), self._summary(pred_context)], dim=1))


class PEMSOptimalPCKPLoss(nn.Module):
    """Pattern-Conditioned Kalman Precision loss for PEMS forecasting.

    Expected shapes by default:
        y_pred: [B, H, N] or [B, H, N, C]
        y_true: [B, H, N] or [B, H, N, C]
        history: [B, T, N] or [B, T, N, C]

    If your model returns [B, N, H], set ``y_time_dim=-1``.

    Loss:
        point anchor
        + spectral precision on Kalman innovation
        + optional spectral precision on raw residual
        + optional AR(1) innovation energy.
    """

    needs_history = True

    def __init__(
        self,
        pred_len: int,
        point_weight: float = 1.0,
        precision_weight: float = 1.0,
        residual_precision_weight: float = 10.0,
        kg_weight: float = 0.0,
        first_weight: float = 0.25,
        rho: float = 0.985,
        init_phi: float = 0.88,
        recent_k: int = 48,
        z_dim: int = 32,
        hidden: int = 96,
        spectral_transform: str = "dct",
        spectral_rank: Optional[int] = None,
        normalize_spectral: bool = True,
        dynamic_scale: float = 0.5,
        log_s_bound: float = 1.0,
        conditioned_spectrum: bool = True,
        static_spectrum: bool = False,
        stopgrad_yhat: bool = True,
        point_loss: str = "mse",
        huber_delta: float = 1.0,
        weight_smooth: float = 1e-3,
        weight_reg: float = 1e-4,
        phi_smooth_weight: float = 1e-3,
        y_time_dim: int = 1,
        x_time_dim: int = 1,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.pred_len = int(pred_len)
        self.point_weight = float(point_weight)
        self.precision_weight = float(precision_weight)
        self.residual_precision_weight = float(residual_precision_weight)
        self.kg_weight = float(kg_weight)
        self.first_weight = float(first_weight)
        self.rho = float(rho)
        self.init_phi = float(init_phi)
        self.spectral_transform = spectral_transform.lower()
        self.normalize_spectral = bool(normalize_spectral)
        self.dynamic_scale = float(dynamic_scale)
        self.log_s_bound = float(log_s_bound)
        self.conditioned_spectrum = bool(conditioned_spectrum)
        self.static_spectrum = bool(static_spectrum)
        self.point_loss = point_loss
        self.huber_delta = float(huber_delta)
        self.weight_smooth = float(weight_smooth)
        self.weight_reg = float(weight_reg)
        self.phi_smooth_weight = float(phi_smooth_weight)
        self.y_time_dim = int(y_time_dim)
        self.x_time_dim = int(x_time_dim)
        self.eps = float(eps)

        if self.spectral_transform in {"fft", "rfft", "fourier"}:
            max_rank = self.pred_len // 2 + 1
        else:
            max_rank = self.pred_len
        self.spectral_rank = max_rank if spectral_rank is None else min(int(spectral_rank), max_rank)

        self.encoder = _PatternEncoder(
            z_dim=z_dim,
            hidden=hidden,
            recent_k=recent_k,
            stopgrad_yhat=stopgrad_yhat,
        )

        self.head_phi = nn.Linear(z_dim, max(1, self.pred_len - 1))
        init_ratio = min(max(self.init_phi / max(self.rho, 1e-6), 1e-4), 1.0 - 1e-4)
        init_logit = math.log(init_ratio / (1.0 - init_ratio))
        nn.init.zeros_(self.head_phi.weight)
        nn.init.constant_(self.head_phi.bias, init_logit)

        self.head_log_s = nn.Linear(z_dim, self.spectral_rank)
        nn.init.zeros_(self.head_log_s.weight)
        nn.init.zeros_(self.head_log_s.bias)
        self.raw_static_log_s = nn.Parameter(torch.zeros(self.spectral_rank))

        self._last_phi: Optional[Tensor] = None
        self._last_weights: Optional[Tensor] = None
        self._last_precision_loss: Optional[Tensor] = None

    @staticmethod
    def _to_btd(tensor: Tensor, time_dim: int) -> Tensor:
        if tensor.dim() < 2:
            raise ValueError("Expected at least [B, T] shaped tensor.")
        td = time_dim % tensor.dim()
        if td == 0:
            raise ValueError("Batch dimension must be dim 0; time_dim cannot be 0.")
        moved = tensor.movedim(td, 1).contiguous()
        return moved.reshape(moved.shape[0], moved.shape[1], -1)

    def _phi(self, z: Tensor, dtype: torch.dtype) -> Tensor:
        raw = self.head_phi(z)
        return (self.rho * torch.sigmoid(raw)).view(z.shape[0], -1, 1).to(dtype=dtype)

    def _innovation(self, residual: Tensor, phi: Tensor) -> Tensor:
        if residual.shape[1] <= 1:
            return math.sqrt(max(self.first_weight, 1e-8)) * residual
        first = math.sqrt(max(self.first_weight, 1e-8)) * residual[:, :1]
        rest = residual[:, 1:] - phi * residual[:, :-1]
        return torch.cat([first, rest], dim=1)

    def _spectral_weights(self, z: Tensor, dtype: torch.dtype) -> Tensor:
        static_log_s = self.raw_static_log_s.to(device=z.device, dtype=z.dtype).view(1, -1)
        if self.conditioned_spectrum and not self.static_spectrum:
            log_s = static_log_s + self.dynamic_scale * torch.tanh(self.head_log_s(z))
        else:
            log_s = static_log_s.expand(z.shape[0], -1)

        # Bounded positive precision; mean normalization prevents trivial scaling.
        log_s = self.log_s_bound * torch.tanh(log_s / max(self.log_s_bound, self.eps))
        log_s = log_s - log_s.mean(dim=1, keepdim=True)
        weights = torch.exp(log_s)
        weights = weights / weights.mean(dim=1, keepdim=True).clamp_min(self.eps)
        return weights.to(dtype=dtype)

    def _spectral_precision(self, signal: Tensor, weights: Tensor) -> Tensor:
        # signal: [B, H, D], weights: [B, K]
        if self.spectral_transform in {"fft", "rfft", "fourier"}:
            coeff = torch.fft.rfft(signal, dim=1)[:, : self.spectral_rank]
            energy = coeff.real.square() + coeff.imag.square()
            weighted = weights[:, :, None] * energy
            if not self.normalize_spectral:
                return weighted.mean()
            numerator = weighted.sum(dim=1)
            trace = (weights.sum(dim=1, keepdim=True) * max(1, self.pred_len)).clamp_min(self.eps)
            return (numerator / trace).mean()

        basis = _dct_basis(self.pred_len, self.spectral_rank, signal.device, signal.dtype)
        coeff = torch.einsum("hk,bhd->bkd", basis, signal)
        weighted = weights[:, :, None] * coeff.square()
        if not self.normalize_spectral:
            return weighted.mean()
        numerator = weighted.sum(dim=1)
        trace = weights.sum(dim=1, keepdim=True).clamp_min(self.eps)
        return (numerator / trace).mean()

    def forward(self, y_pred: Tensor, y_true: Tensor, history: Optional[Tensor] = None) -> Tensor:
        if history is None:
            raise ValueError(
                "PEMSOptimalPCKPLoss requires history. "
                "Call loss = criterion(y_pred, y_true, history=batch_x)."
            )

        pred = self._to_btd(y_pred, self.y_time_dim)
        true = self._to_btd(y_true, self.y_time_dim)
        hist = self._to_btd(history, self.x_time_dim)

        if pred.shape != true.shape:
            raise ValueError(f"y_pred and y_true must have the same flattened shape, got {pred.shape} and {true.shape}.")
        if pred.shape[1] != self.pred_len:
            raise ValueError(f"Expected pred_len={self.pred_len}, but got time length {pred.shape[1]}.")

        residual = true - pred
        z = self.encoder(hist, pred)
        phi = self._phi(z, residual.dtype)
        innovation = self._innovation(residual, phi)
        weights = self._spectral_weights(z, residual.dtype)

        point = _point_loss(pred, true, self.point_loss, self.huber_delta)
        precision = self._spectral_precision(innovation, weights)
        total = self.point_weight * point + self.precision_weight * precision

        if self.residual_precision_weight:
            total = total + self.residual_precision_weight * self._spectral_precision(residual, weights)
        if self.kg_weight:
            total = total + self.kg_weight * innovation.square().mean()
        if self.weight_smooth and weights.shape[1] > 1:
            total = total + self.weight_smooth * (weights[:, 1:] - weights[:, :-1]).square().mean()
        if self.weight_reg:
            total = total + self.weight_reg * torch.log(weights.clamp_min(self.eps)).square().mean()
        if self.phi_smooth_weight and phi.shape[1] > 1:
            total = total + self.phi_smooth_weight * (phi[:, 1:] - phi[:, :-1]).square().mean()

        self._last_phi = phi.detach()
        self._last_weights = weights.detach()
        self._last_precision_loss = precision.detach()
        return total

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        out: Dict[str, float] = {
            "precision_weight": self.precision_weight,
            "residual_precision_weight": self.residual_precision_weight,
            "kg_weight": self.kg_weight,
            "spectral_rank": float(self.spectral_rank),
            "is_fft": float(self.spectral_transform in {"fft", "rfft", "fourier"}),
        }
        if self._last_phi is not None:
            out["phi_mean"] = float(self._last_phi.mean().cpu())
            out["phi_std"] = float(self._last_phi.std(unbiased=False).cpu())
        if self._last_weights is not None:
            out["precision_s_mean"] = float(self._last_weights.mean().cpu())
            out["precision_s_std"] = float(self._last_weights.std(unbiased=False).cpu())
            out["precision_s_max"] = float(self._last_weights.max().cpu())
        if self._last_precision_loss is not None:
            out["innovation_precision_loss"] = float(self._last_precision_loss.cpu())
        return out


PEMS_PCKP_PRESETS = {
    # Best single default in our PEMS validation-selected runs.
    "pems_dct": dict(
        spectral_transform="dct",
        normalize_spectral=True,
        precision_weight=1.00,
        residual_precision_weight=10.00,
        kg_weight=0.00,
        rho=0.985,
        init_phi=0.88,
        recent_k=48,
        z_dim=32,
        hidden=96,
        dynamic_scale=0.5,
        log_s_bound=1.0,
    ),
    # Strong FFT candidate; often selected on some horizons.
    "pems_fft": dict(
        spectral_transform="fft",
        normalize_spectral=False,
        precision_weight=0.05,
        residual_precision_weight=0.30,
        kg_weight=0.00,
        rho=0.985,
        init_phi=0.88,
        recent_k=48,
        z_dim=32,
        hidden=96,
        dynamic_scale=0.5,
        log_s_bound=1.0,
    ),
    # FFT residual pattern plus explicit Kalman innovation energy.
    "pems_fft_kg": dict(
        spectral_transform="fft",
        normalize_spectral=False,
        precision_weight=0.00,
        residual_precision_weight=0.20,
        kg_weight=0.50,
        rho=0.985,
        init_phi=0.88,
        recent_k=48,
        z_dim=32,
        hidden=96,
        dynamic_scale=0.5,
        log_s_bound=1.0,
    ),
    # Lightweight FFT candidate.
    "pems_fft_light": dict(
        spectral_transform="fft",
        normalize_spectral=False,
        precision_weight=0.00,
        residual_precision_weight=0.10,
        kg_weight=0.00,
        rho=0.985,
        init_phi=0.88,
        recent_k=48,
        z_dim=32,
        hidden=96,
        dynamic_scale=0.5,
        log_s_bound=1.0,
    ),
}


def make_pems_pckp_loss(pred_len: int, preset: str = "pems_dct", **kwargs) -> PEMSOptimalPCKPLoss:
    """Create a PEMS PCKP loss.

    Example:
        criterion = make_pems_pckp_loss(pred_len=12, preset="pems_dct").cuda()
        loss = criterion(y_pred, y_true, history=batch_x)
    """
    if preset not in PEMS_PCKP_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Available: {sorted(PEMS_PCKP_PRESETS)}")
    cfg = dict(PEMS_PCKP_PRESETS[preset])
    cfg.update(kwargs)
    return PEMSOptimalPCKPLoss(pred_len=pred_len, **cfg)

