from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
from torch import nn
from torch.nn import functional as F


def _as_bhc(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor.unsqueeze(-1)
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have shape [B, H, C] or [B, H], got {tuple(tensor.shape)}")
    return tensor


def _safe_logit(x: float) -> torch.Tensor:
    x = min(max(float(x), 1e-4), 1.0 - 1e-4)
    return torch.tensor(math.log(x / (1.0 - x)), dtype=torch.float32)


def _masked_mean(value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return value.mean()
    mask = mask.to(device=value.device, dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def residual_autocorrelation_penalty(
    residual: torch.Tensor,
    max_lag: int = 6,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Squared residual ACF penalty over the forecast horizon."""
    residual = _as_bhc(residual, "residual")
    horizon = residual.shape[1]
    if horizon <= 2 or max_lag <= 0:
        return residual.new_tensor(0.0)
    max_lag = min(int(max_lag), horizon - 1)

    if mask is not None:
        mask = _as_bhc(mask, "mask").to(device=residual.device, dtype=residual.dtype)
        residual = torch.where(mask > 0, residual, residual.new_zeros(()))
        denom_count = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = residual.sum(dim=1, keepdim=True) / denom_count
    else:
        mask = None
        mean = residual.mean(dim=1, keepdim=True)

    centered = residual - mean
    if mask is not None:
        centered = centered * mask
        denom = (centered.pow(2).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).clamp_min(eps)
    else:
        denom = centered.pow(2).mean(dim=1).clamp_min(eps)

    penalties = []
    for lag in range(1, max_lag + 1):
        left = centered[:, :-lag, :]
        right = centered[:, lag:, :]
        if mask is None:
            corr = (left * right).mean(dim=1) / denom
            penalties.append(corr.pow(2).mean())
        else:
            pair_mask = mask[:, :-lag, :] * mask[:, lag:, :]
            num = (left * right * pair_mask).sum(dim=1) / pair_mask.sum(dim=1).clamp_min(1.0)
            corr = num / denom
            penalties.append(_masked_mean(corr.pow(2), (pair_mask.sum(dim=1) > 0).to(corr.dtype)))
    return torch.stack(penalties).mean()


class KalmanGeometryLoss(nn.Module):
    """Kalman-style multi-horizon forecasting loss.

    The loss keeps a standard point loss as the main anchor and adds an AR(1)
    Kalman innovation likelihood over horizon residuals:

        e_t = y_t - yhat_t
        innovation_t = e_t - phi * e_{t-1}

    This is useful when future-step errors are correlated, which is common in
    traffic-flow forecasting datasets such as PEMS.
    """

    def __init__(
        self,
        point_loss: str = "mse",
        point_weight: float = 1.0,
        nll_weight: float = 0.05,
        max_phi: float = 0.85,
        init_phi: float = 0.65,
        positive_phi: bool = True,
        normalize_residual: bool = True,
        horizon_weight_power: float = 0.5,
        horizon_weight_ref: float = 12.0,
        max_effective_nll_weight: float = 0.20,
        white_weight: float = 0.0,
        max_lag: int = 6,
        jitter: float = 1e-4,
        return_components: bool = False,
    ) -> None:
        super().__init__()
        if point_loss not in {"mse", "mae", "huber"}:
            raise ValueError("point_loss must be one of: mse, mae, huber")
        self.point_loss = point_loss
        self.point_weight = float(point_weight)
        self.nll_weight = float(nll_weight)
        self.max_phi = float(max_phi)
        self.positive_phi = bool(positive_phi)
        self.normalize_residual = bool(normalize_residual)
        self.horizon_weight_power = float(horizon_weight_power)
        self.horizon_weight_ref = float(horizon_weight_ref)
        self.max_effective_nll_weight = float(max_effective_nll_weight)
        self.white_weight = float(white_weight)
        self.max_lag = int(max_lag)
        self.jitter = float(jitter)
        self.return_components = bool(return_components)

        init_phi = min(max(float(init_phi), 0.0), self.max_phi * 0.99)
        if self.positive_phi:
            self.raw_phi = nn.Parameter(_safe_logit(init_phi / max(self.max_phi, 1e-6)))
        else:
            ratio = min(max(init_phi / max(self.max_phi, 1e-6), -0.99), 0.99)
            self.raw_phi = nn.Parameter(torch.atanh(torch.tensor(ratio, dtype=torch.float32)))
        self.log_q = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))
        self.log_r = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))
        self.log_p0 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

    def _phi(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raw = self.raw_phi.to(device=device, dtype=dtype)
        if self.positive_phi:
            return self.max_phi * torch.sigmoid(raw)
        return self.max_phi * torch.tanh(raw)

    def _positive(self, value: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return F.softplus(value.to(device=device, dtype=dtype)) + self.jitter

    def _effective_nll_weight(self, horizon: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ref = max(float(self.horizon_weight_ref), 1.0)
        scale = (float(horizon) / ref) ** self.horizon_weight_power if self.horizon_weight_power else 1.0
        weight = self.nll_weight * scale
        if self.max_effective_nll_weight > 0:
            weight = min(weight, self.max_effective_nll_weight)
        return torch.as_tensor(weight, device=device, dtype=dtype)

    def _point(self, y_pred: torch.Tensor, y_true: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        diff = y_pred - y_true
        if self.point_loss == "mse":
            value = diff.pow(2)
        elif self.point_loss == "mae":
            value = diff.abs()
        else:
            value = F.huber_loss(y_pred, y_true, reduction="none", delta=1.0)
        return _masked_mean(value, mask)

    def _residual_scale(
        self,
        y_true: torch.Tensor,
        residual: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.normalize_residual:
            return residual.new_ones((1, 1, residual.shape[-1]))
        with torch.no_grad():
            if mask is None:
                scale = y_true.std(dim=(0, 1), keepdim=True, unbiased=False)
            else:
                count = mask.sum(dim=(0, 1), keepdim=True).clamp_min(1.0)
                mean = (y_true * mask).sum(dim=(0, 1), keepdim=True) / count
                var = ((y_true - mean).pow(2) * mask).sum(dim=(0, 1), keepdim=True) / count
                scale = torch.sqrt(var)
        return scale.clamp_min(1e-3)

    def _kalman_nll(
        self,
        residual: torch.Tensor,
        y_true: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch, horizon, channels = residual.shape
        del batch, channels
        dtype = residual.dtype
        device = residual.device
        scale = self._residual_scale(y_true, residual, mask)
        z = residual / scale

        phi = self._phi(device, dtype)
        q = self._positive(self.log_q, device, dtype)
        r = self._positive(self.log_r, device, dtype)
        p0 = self._positive(self.log_p0, device, dtype)

        var0 = (p0 + r).clamp_min(self.jitter)
        first = z[:, :1, :].pow(2) / var0 + torch.log(var0)
        if mask is None:
            first_loss = first.mean()
        else:
            first_loss = _masked_mean(first, mask[:, :1, :])

        if horizon <= 1:
            return 0.5 * first_loss

        innovation = z[:, 1:, :] - phi * z[:, :-1, :]
        var = (q + r).clamp_min(self.jitter)
        rest = innovation.pow(2) / var + torch.log(var)
        if mask is None:
            rest_loss = rest.mean()
        else:
            pair_mask = mask[:, 1:, :] * mask[:, :-1, :]
            rest_loss = _masked_mean(rest, pair_mask)
        return 0.5 * (first_loss + rest_loss)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        y_pred = _as_bhc(y_pred, "y_pred")
        y_true = _as_bhc(y_true, "y_true")
        if y_pred.shape != y_true.shape:
            raise ValueError(f"y_pred and y_true must have the same shape, got {y_pred.shape} and {y_true.shape}")

        finite_mask = torch.isfinite(y_pred) & torch.isfinite(y_true)
        if mask is not None:
            mask = _as_bhc(mask, "mask").to(device=y_true.device)
            if mask.shape[-1] == 1 and y_true.shape[-1] != 1:
                mask = mask.expand_as(y_true)
            mask = (mask > 0) & finite_mask
        elif not finite_mask.all():
            mask = finite_mask

        if mask is not None:
            mask = mask.to(dtype=y_true.dtype)
            y_pred = torch.where(mask > 0, y_pred, torch.zeros_like(y_pred))
            y_true = torch.where(mask > 0, y_true, torch.zeros_like(y_true))

        residual = y_true - y_pred
        point = self._point(y_pred, y_true, mask)
        kalman_nll = self._kalman_nll(residual, y_true, mask)
        nll_weight = self._effective_nll_weight(y_true.shape[1], y_true.device, y_true.dtype)
        white = residual_autocorrelation_penalty(residual, max_lag=self.max_lag, mask=mask)
        total = self.point_weight * point + nll_weight * kalman_nll + self.white_weight * white

        if not self.return_components:
            return total
        parts = {
            "loss": total.detach(),
            "point": point.detach(),
            "kalman_nll": kalman_nll.detach(),
            "white": white.detach(),
            "effective_nll_weight": nll_weight.detach(),
            "phi": self._phi(y_true.device, y_true.dtype).detach(),
        }
        return total, parts

    @torch.no_grad()
    def kalman_parameters(self) -> Dict[str, float]:
        device = self.raw_phi.device
        dtype = self.raw_phi.dtype
        return {
            "phi": float(self._phi(device, dtype).cpu()),
            "q": float(self._positive(self.log_q, device, dtype).cpu()),
            "r": float(self._positive(self.log_r, device, dtype).cpu()),
            "p0": float(self._positive(self.log_p0, device, dtype).cpu()),
        }


@dataclass(frozen=True)
class KalmanCandidate:
    name: str
    description: str
    kwargs: Dict[str, float | str | bool | int]


TRAFFIC_KALMAN_CANDIDATES: Dict[str, KalmanCandidate] = {
    "fixed": KalmanCandidate(
        name="fixed",
        description="Conservative AR(1) geometry. Good when MSE is already strong.",
        kwargs={
            "point_loss": "mse",
            "point_weight": 1.0,
            "nll_weight": 0.03,
            "max_phi": 0.80,
            "init_phi": 0.55,
            "horizon_weight_power": 0.0,
            "horizon_weight_ref": 12.0,
            "max_effective_nll_weight": 0.10,
            "white_weight": 0.0,
        },
    ),
    "horizon": KalmanCandidate(
        name="horizon",
        description="Recommended default for PEMS-style multi-step traffic forecasting.",
        kwargs={
            "point_loss": "mse",
            "point_weight": 1.0,
            "nll_weight": 0.05,
            "max_phi": 0.85,
            "init_phi": 0.65,
            "horizon_weight_power": 0.5,
            "horizon_weight_ref": 12.0,
            "max_effective_nll_weight": 0.20,
            "white_weight": 0.0,
        },
    ),
    "strong": KalmanCandidate(
        name="strong",
        description="Stronger residual coupling. Often useful for congested or highly autocorrelated traffic.",
        kwargs={
            "point_loss": "mse",
            "point_weight": 1.0,
            "nll_weight": 0.10,
            "max_phi": 0.985,
            "init_phi": 0.75,
            "horizon_weight_power": 0.0,
            "horizon_weight_ref": 12.0,
            "max_effective_nll_weight": 0.20,
            "white_weight": 0.0,
        },
    ),
}


def make_traffic_kalman_loss(
    candidate: str = "horizon",
    return_components: bool = False,
    **overrides: object,
) -> KalmanGeometryLoss:
    """Build a ready-to-use traffic forecasting Kalman geometry loss."""
    if candidate not in TRAFFIC_KALMAN_CANDIDATES:
        raise KeyError(f"Unknown candidate {candidate}. Choose from {sorted(TRAFFIC_KALMAN_CANDIDATES)}")
    kwargs = dict(TRAFFIC_KALMAN_CANDIDATES[candidate].kwargs)
    kwargs.update(overrides)
    kwargs["return_components"] = return_components
    return KalmanGeometryLoss(**kwargs)


def make_traffic_kalman_candidates(**overrides: object) -> Dict[str, KalmanGeometryLoss]:
    """Return the 3-candidate validation-selection family."""
    return {
        name: make_traffic_kalman_loss(name, **overrides)
        for name in TRAFFIC_KALMAN_CANDIDATES
    }


def parameters_with_loss(
    model: nn.Module,
    loss_fn: nn.Module,
) -> Iterable[nn.Parameter]:
    """Use this when constructing the optimizer.

    KalmanGeometryLoss has a few trainable scalar geometry parameters. They
    should be optimized together with the forecasting model.
    """
    return list(model.parameters()) + list(loss_fn.parameters())


class MaskedKalmanMainLoss(nn.Module):
    """Runner-level *main* loss adapter for BasicTS.

    This replaces ``masked_mae`` as ``CFG.TRAIN.LOSS``. It wraps a
    :class:`KalmanGeometryLoss` so that the AR(1) innovation geometry shapes the
    *primary* training gradient jointly with the point (MAE) term, instead of
    being a small auxiliary add-on.

    Why a dedicated adapter:
      * BasicTS calls the loss as ``loss_fn(prediction=..., target=..., null_val=...)``
        and uses ``inspect.signature`` to pick covariates. A bare ``nn.Module``
        exposes only ``(*args, **kwargs)`` and breaks that introspection, so we
        give ``forward`` an explicit ``(prediction, target, null_val)`` signature.
      * BasicTS computes this loss on the **original (inverse-transformed) scale**
        with the dataset's ``null_val`` (0 for PEMS). We translate ``null_val``
        into a proper validity mask here — this is the correct missing-data mask,
        unlike the old normalized-space ``target != 0`` heuristic.
      * Input tensors are ``[B, L, N, C]``; KalmanGeometryLoss wants ``[B, H, C]``.
        We treat horizon L as the time axis and fold N*C into the channel axis.

    The wrapped ``KalmanGeometryLoss`` carries learnable scalars (phi/q/r/p0).
    For them to be optimized, this module must live as a sub-module of the model
    (so ``model.parameters()`` picks it up). The custom runner re-binds
    ``self.loss`` to that very sub-module after the model is built.
    """

    def __init__(
        self,
        point_loss: str = "mae",
        point_weight: float = 1.0,
        nll_weight: float = 0.05,
        max_phi: float = 0.85,
        init_phi: float = 0.65,
        horizon_weight_power: float = 0.5,
        horizon_weight_ref: float = 12.0,
        max_effective_nll_weight: float = 0.20,
        white_weight: float = 0.0,
        max_lag: int = 6,
        normalize_residual: bool = True,
        nll_clamp: float = 50.0,
    ) -> None:
        super().__init__()
        self.kalman = KalmanGeometryLoss(
            point_loss=point_loss,
            point_weight=point_weight,
            nll_weight=nll_weight,
            max_phi=max_phi,
            init_phi=init_phi,
            normalize_residual=normalize_residual,
            horizon_weight_power=horizon_weight_power,
            horizon_weight_ref=horizon_weight_ref,
            max_effective_nll_weight=max_effective_nll_weight,
            white_weight=white_weight,
            max_lag=max_lag,
            return_components=False,
        )
        self.nll_clamp = float(nll_clamp)

    @staticmethod
    def _to_bhc(tensor: torch.Tensor) -> torch.Tensor:
        # [B, L, N, C] -> [B, L, N*C] so horizon L is the Kalman time axis.
        if tensor.ndim == 4:
            b, l, n, c = tensor.shape
            return tensor.reshape(b, l, n * c)
        return tensor

    def _build_mask(self, target: torch.Tensor, null_val: float) -> torch.Tensor:
        if null_val is None or (isinstance(null_val, float) and math.isnan(null_val)):
            mask = ~torch.isnan(target)
        else:
            eps = 5e-5
            ref = torch.tensor(null_val, device=target.device, dtype=target.dtype)
            mask = ~torch.isclose(target, ref.expand_as(target), atol=eps, rtol=0.0)
        return mask.to(target.dtype)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        null_val: float = float("nan"),
    ) -> torch.Tensor:
        mask = self._build_mask(target, null_val)
        pred = self._to_bhc(prediction)
        true = self._to_bhc(target)
        mask = self._to_bhc(mask)

        loss = self.kalman(pred, true, mask=mask)
        if not torch.isfinite(loss):
            # Fall back to a plain masked-MAE so a degenerate batch never kills
            # the run (keeps the gradient well-defined). NOTE: we must NOT clamp
            # the total loss — on the original scale the point (MAE) term is the
            # primary gradient and legitimately ranges ~15-60 early in training;
            # a hard ceiling would zero its gradient. The NLL term is internally
            # bounded (residuals are normalized by target std, and the +log(var)
            # term self-regularizes), and gradient clipping (max_norm=5.0) is the
            # actual backstop against rare spikes.
            diff = (pred - true).abs() * mask
            return diff.sum() / mask.sum().clamp_min(1.0)
        return loss

    @torch.no_grad()
    def kalman_parameters(self) -> Dict[str, float]:
        return self.kalman.kalman_parameters()

