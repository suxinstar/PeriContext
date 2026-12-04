import torch
import torch.nn.functional as F


def _build_soft_masks(num_bins: int, cutoff: int, device, dtype):
    freq_idx = torch.arange(num_bins, device=device, dtype=torch.float32)
    transition = 1.5
    low_mask = torch.sigmoid((cutoff - freq_idx) / transition)
    low_mask[0] = 1.0
    high_mask = 1.0 - low_mask
    high_mask[0] = 0.0
    return low_mask.to(dtype), high_mask.to(dtype)


def dual_view_loss(target, daily, weekly, residual, F_low):
    target_fft = torch.fft.rfft(target, dim=1)
    num_bins = target_fft.size(1)

    if num_bins <= 1:
        zero = target.new_tensor(0.0)
        return zero, F.smooth_l1_loss(residual, target)

    periodic = daily + weekly

    cutoff = max(1, min(F_low, num_bins - 1))
    periodic_mask, residual_mask = _build_soft_masks(
        num_bins=num_bins,
        cutoff=cutoff,
        device=target.device,
        dtype=target_fft.dtype,
    )

    periodic_teacher = torch.fft.irfft(
        target_fft * periodic_mask.view(1, num_bins, 1),
        n=target.size(1),
        dim=1,
    )
    residual_teacher = torch.fft.irfft(
        target_fft * residual_mask.view(1, num_bins, 1),
        n=target.size(1),
        dim=1,
    )

    loss_periodic = F.smooth_l1_loss(periodic, periodic_teacher)
    loss_residual = F.smooth_l1_loss(residual, residual_teacher)

    return loss_periodic, loss_residual


def residual_teacher_view(target, F_low):
    """Return the high-frequency residual *teacher* for the Dual-View split.

    This reuses the exact soft-mask logic of ``dual_view_loss`` so the teacher
    consumed by the Kaleido-Dual geometry loss is guaranteed identical to the
    one the residual branch is aligned against. [B, P, N] -> [B, P, N].
    """
    target_fft = torch.fft.rfft(target, dim=1)
    num_bins = target_fft.size(1)

    if num_bins <= 1:
        return target

    cutoff = max(1, min(F_low, num_bins - 1))
    _, residual_mask = _build_soft_masks(
        num_bins=num_bins,
        cutoff=cutoff,
        device=target.device,
        dtype=target_fft.dtype,
    )
    residual_teacher = torch.fft.irfft(
        target_fft * residual_mask.view(1, num_bins, 1),
        n=target.size(1),
        dim=1,
    )
    return residual_teacher
