from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class PEMSKalmanPatternLoss(nn.Module):
    """A strong practical loss for PEMS-style traffic forecasting.

    Expected tensors:
        y_pred, y_true: [B, H, N] or [B, H, N, C]

    The loss is intentionally performance-oriented for traffic data:
    - point loss keeps one-step accuracy stable;
    - frequency loss captures daily/periodic traffic patterns;
    - difference loss preserves local trend/slope;
    - Kalman innovation loss models residual propagation across horizons.

    Recommended starting point:
        loss_fn = PEMSKalmanPatternLoss(preset="auto")
    """

    def __init__(
        self,
        preset: str = "auto",
        point: str = "mse",
        point_weight: float | None = None,
        kalman_weight: float | None = None,
        freq_weight: float | None = None,
        diff_weight: float | None = None,
        phi: float = 0.88,
        huber_delta: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.preset = preset
        self.point = point.lower()
        self.huber_delta = float(huber_delta)
        self.eps = float(eps)

        # If a weight is None, it is filled dynamically from pred_len.
        self.point_weight = point_weight
        self.kalman_weight = kalman_weight
        self.freq_weight = freq_weight
        self.diff_weight = diff_weight

        # Keep phi fixed by default. This is safer for sharing with external code:
        # no optimizer param groups need to be changed.
        self.register_buffer("phi", torch.tensor(float(phi)))

    def _weights(self, pred_len: int) -> tuple[float, float, float, float]:
        if self.preset == "pems12":
            defaults = (1.0, 1.0, 0.20, 0.00)
        elif self.preset == "pems48":
            defaults = (1.0, 0.003, 0.20, 0.10)
        elif self.preset == "safe":
            defaults = (1.0, 0.001, 0.20, 0.10)
        elif self.preset == "kalman_heavy":
            defaults = (1.0, 0.30, 0.00, 0.00)
        elif self.preset == "auto":
            # In our PEMS runs, H=12 often liked a stronger Kalman/frequency
            # hybrid; H=48 was more stable with small-KG + frequency + slope.
            if pred_len <= 12:
                defaults = (1.0, 1.0, 0.20, 0.00)
            else:
                defaults = (1.0, 0.003, 0.20, 0.10)
        else:
            raise ValueError(f"Unknown preset: {self.preset}")

        pw, kw, fw, dw = defaults
        return (
            float(self.point_weight if self.point_weight is not None else pw),
            float(self.kalman_weight if self.kalman_weight is not None else kw),
            float(self.freq_weight if self.freq_weight is not None else fw),
            float(self.diff_weight if self.diff_weight is not None else dw),
        )

    def _flatten_channels(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x
        if x.ndim == 4:
            b, h, n, c = x.shape
            return x.reshape(b, h, n * c)
        raise ValueError(f"Expected [B,H,N] or [B,H,N,C], got shape={tuple(x.shape)}")

    def _point_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.point == "mse":
            return F.mse_loss(y_pred, y_true)
        if self.point in {"mae", "l1"}:
            return F.l1_loss(y_pred, y_true)
        if self.point in {"huber", "smooth_l1"}:
            return F.smooth_l1_loss(y_pred, y_true, beta=self.huber_delta)
        raise ValueError(f"Unknown point loss: {self.point}")

    def _kalman_innovation_loss(self, residual: torch.Tensor) -> torch.Tensor:
        if residual.shape[1] <= 1:
            return residual.new_tensor(0.0)
        phi = self.phi.to(device=residual.device, dtype=residual.dtype).clamp(0.0, 0.999)
        innovation = residual[:, 1:, :] - phi * residual[:, :-1, :]
        first = 0.25 * residual[:, :1, :].pow(2).mean()
        return first + innovation.pow(2).mean()

    def _frequency_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        pred_fft = torch.fft.rfft(y_pred, dim=1)
        true_fft = torch.fft.rfft(y_true, dim=1)
        pred_mag = torch.log1p(pred_fft.abs())
        true_mag = torch.log1p(true_fft.abs())
        pred_mag = pred_mag / pred_mag.detach().mean(dim=1, keepdim=True).clamp_min(self.eps)
        true_mag = true_mag / true_mag.detach().mean(dim=1, keepdim=True).clamp_min(self.eps)
        return F.mse_loss(pred_mag, true_mag)

    def _diff_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if y_pred.shape[1] <= 1:
            return y_pred.new_tensor(0.0)
        return F.mse_loss(y_pred[:, 1:, :] - y_pred[:, :-1, :], y_true[:, 1:, :] - y_true[:, :-1, :])

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        y_pred = self._flatten_channels(y_pred)
        y_true = self._flatten_channels(y_true)
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shape mismatch: pred={tuple(y_pred.shape)}, true={tuple(y_true.shape)}")

        _, pred_len, _ = y_pred.shape
        point_w, kalman_w, freq_w, diff_w = self._weights(pred_len)

        residual = y_pred - y_true
        loss = point_w * self._point_loss(y_pred, y_true)
        if kalman_w:
            loss = loss + kalman_w * self._kalman_innovation_loss(residual)
        if freq_w:
            loss = loss + freq_w * self._frequency_loss(y_pred, y_true)
        if diff_w:
            loss = loss + diff_w * self._diff_loss(y_pred, y_true)
        return loss


if __name__ == "__main__":
    # Quick smoke test.
    pred = torch.randn(8, 12, 307, requires_grad=True)
    true = torch.randn(8, 12, 307)
    loss = PEMSKalmanPatternLoss(preset="auto")
    value = loss(pred, true)
    value.backward()
    print(float(value.detach()))
