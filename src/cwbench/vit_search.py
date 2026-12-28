from __future__ import annotations

import torch
from torch import nn

from .inputs import validate_inputs
from .models import MaskAwareViT


class FullBandViT(nn.Module):
    """Complete stride-one scan; recompute only maximizing windows for gradients."""

    def __init__(self, time_bins: int = 224, frequency_bins: int = 10,
                 window_batch_size: int = 8) -> None:
        super().__init__()
        if window_batch_size < 1:
            raise ValueError("window batch size must be positive")
        self.local_model = MaskAwareViT(time_bins, frequency_bins)
        self.frequency_bins = frequency_bins
        self.window_batch_size = window_batch_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        validate_inputs(inputs)
        batch = inputs.shape[0]
        count = inputs.shape[-1] - self.frequency_bins + 1
        if batch == 0 or count < 1:
            raise ValueError("require nonempty batch and a complete frequency window")
        best = inputs.new_full((batch,), -torch.inf)
        positions = torch.zeros(batch, device=inputs.device, dtype=torch.long)
        with torch.no_grad():
            for start in range(0, count, self.window_batch_size):
                patches = torch.cat([inputs[..., offset:offset + self.frequency_bins]
                                     for offset in range(start, min(start + self.window_batch_size, count))])
                scores = self.local_model(patches).reshape(-1, batch)
                if not torch.isfinite(scores).all():
                    raise RuntimeError("nonfinite local ViT score")
                values, indices = scores.max(dim=0)
                replace = values > best
                positions = torch.where(replace, indices + start, positions)
                best = torch.maximum(best, values)
        if not torch.is_grad_enabled():
            return best
        offsets = positions[:, None] + torch.arange(self.frequency_bins, device=inputs.device)[None]
        indices = offsets[:, None, None, None, :].expand(*inputs.shape[:-1], self.frequency_bins)
        selected = inputs.gather(-1, indices)
        rescored = self.local_model(selected)
        return rescored + (best - rescored).detach()
