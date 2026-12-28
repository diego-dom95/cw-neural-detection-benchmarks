from __future__ import annotations

import math

import torch
from torch import nn


class CompleteFrequencySearch(nn.Module):
    """The same differentiable maximum over every stride-one window for either class."""

    def __init__(self, local_model: nn.Module, frequency_bins: int,
                 window_batch_size: int = 16) -> None:
        super().__init__()
        if frequency_bins <= 0 or window_batch_size <= 0:
            raise ValueError("window width and batch size must be positive")
        self.local_model = local_model
        self.frequency_bins = frequency_bins
        self.window_batch_size = window_batch_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        count = inputs.shape[-1] - self.frequency_bins + 1
        if count <= 0 or inputs.shape[0] == 0:
            raise ValueError("nonempty input must contain a complete frequency window")
        maxima = []
        for first in range(0, count, self.window_batch_size):
            stops = range(first, min(first + self.window_batch_size, count))
            patches = torch.cat([inputs[..., start:start + self.frequency_bins]
                                 for start in stops], dim=0)
            scores = self.local_model(patches)
            if scores.shape != (patches.shape[0],):
                raise ValueError("local model must return one logit per example")
            maxima.append(scores.reshape(-1, inputs.shape[0]).amax(dim=0))
        return torch.stack(maxima).amax(dim=0)


def _scores(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 1 or not values.numel() or not torch.isfinite(values).all():
        raise ValueError("scores must be a nonempty finite vector")
    return values.detach().double()


def calibrate_threshold(noise_scores: torch.Tensor, false_alarm_probability: float = 0.01) -> float:
    if not math.isfinite(false_alarm_probability) or not 0 < false_alarm_probability < 1:
        raise ValueError("false-alarm probability must lie in (0, 1)")
    return float(torch.quantile(_scores(noise_scores), 1 - false_alarm_probability,
                               interpolation="higher"))


def count_exceedances(scores: torch.Tensor, threshold: float) -> dict:
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values = _scores(scores)
    detections = int((values > threshold).sum())
    return {"count": values.numel(), "exceedances": detections,
            "fraction": detections / values.numel(), "threshold": threshold,
            "comparison": "strictly greater than"}
