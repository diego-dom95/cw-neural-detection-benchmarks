from __future__ import annotations

import torch


def pack_inputs(sfts: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Pack [B,D,T,F] complex SFTs and [B,D,T] masks as [B,D,3,T,F]."""
    if sfts.ndim != 4 or sfts.shape[1] != 2 or not torch.is_complex(sfts):
        raise ValueError("SFTs must be complex [batch, 2, time, frequency]")
    if valid.shape != sfts.shape[:3] or valid.device != sfts.device:
        raise ValueError("validity must match SFT batch, detector, time and device")
    if not torch.all((valid == 0) | (valid == 1)):
        raise ValueError("validity must be binary")
    mask = valid.bool().unsqueeze(-1).expand_as(sfts)
    if not torch.isfinite(sfts[mask]).all():
        raise ValueError("valid SFT coefficients must be finite")
    cleaned = torch.where(mask, sfts, torch.zeros_like(sfts))
    return torch.stack((cleaned.real, cleaned.imag, mask.to(cleaned.real.dtype)), dim=2)


def validate_inputs(inputs: torch.Tensor) -> None:
    if inputs.ndim != 5 or inputs.shape[1:3] != (2, 3):
        raise ValueError("expected [batch, 2, 3, time, frequency]")
    if not inputs.is_floating_point() or not torch.isfinite(inputs).all():
        raise ValueError("packed inputs must be finite floating-point values")
    mask = inputs[:, :, 2]
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("validity must be binary")
    if not torch.equal(mask, mask[..., :1].expand_as(mask)):
        raise ValueError("validity represents missing detector-time cells")
    if torch.any(inputs[:, :, :2].masked_select(~mask.bool().unsqueeze(2)) != 0):
        raise ValueError("missing SFTs must have zero quadratures")
