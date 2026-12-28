import math

import torch
from torch import nn

from .inputs import validate_inputs


WINDOW_BINS = 10


class BandPower(nn.Module):
    """Maximum unnormalized power over all fixed-width, stride-one frequency windows."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        validate_inputs(inputs)
        if inputs.shape[0] == 0 or inputs.shape[-2] == 0 or inputs.shape[-1] < WINDOW_BINS:
            raise ValueError("require nonempty batch/time and at least 10 frequency bins")
        power = (inputs[:, :, 0].square() + inputs[:, :, 1].square()).sum(dim=(1, 2))
        return power.unfold(-1, WINDOW_BINS, 1).sum(dim=-1).amax(dim=-1)


class TrackPower(nn.Module):
    """Sum one or three bins per detector and SFT, then maximize over trial tracks.

    Supply integer center bins [track, detector, time] relative to the input crop.
    Banks built with from_stream store coordinates (RA, Dec, f0, f1).
    """

    def __init__(self, bins: torch.Tensor, frequency_bins: int, *, width: int = 1,
                 chunk_size: int = 4096):
        super().__init__()
        if bins.ndim != 3 or bins.shape[1] != 2 or not bins.numel():
            raise ValueError("expected nonempty tracks [trial, 2, time]")
        if bins.dtype not in (torch.int32, torch.int64):
            raise ValueError("track bins must be integer indices")
        if type(chunk_size) is not int or chunk_size < 1 or type(width) is not int or width not in (1, 3):
            raise ValueError("require positive chunk size and width 1 or 3")
        margin = width // 2
        if type(frequency_bins) is not int or bins.min() < margin or bins.max() >= frequency_bins - margin:
            raise ValueError("track support leaves the frequency band")
        self.frequency_bins = frequency_bins
        self.width = width
        self.chunk_size = chunk_size
        self.register_buffer("bins", bins.contiguous())
        self.register_buffer("coordinates", None)

    @classmethod
    @torch.no_grad()
    def from_stream(cls, stream, *, sky_points: int = 1024, width: int = 1,
                    chunk_size: int = 4096):
        """Build the all-sky grid once, independently of any injected source."""
        if any(type(value) is not int or value < 1 for value in (sky_points, chunk_size)):
            raise ValueError("sky_points and chunk_size must be positive integers")
        simulator = stream.simulator
        config = stream.benchmark
        device = simulator.device
        sky = torch.arange(sky_points, device=device, dtype=torch.float64)
        alpha = (sky * math.pi * (3 - math.sqrt(5))) % (2 * math.pi)
        delta = torch.asin(1 - 2 * (sky + 0.5) / sky_points)
        frequencies = torch.linspace(
            config.reference_frequency, config.reference_frequency + config.source_bandwidth,
            max(2, round(2 * config.source_bandwidth * config.tsft) + 1),
            device=device, dtype=torch.float64)
        spins = torch.linspace(config.minimum_spindown, config.maximum_spindown, 3,
                               device=device, dtype=torch.float64)
        trials = torch.cartesian_prod(frequencies, spins)
        coordinates = torch.cat((torch.stack((alpha, delta), dim=1).repeat_interleave(len(trials), 0),
                                 trials.repeat(sky_points, 1)), dim=1)
        offsets = simulator.time_offsets[simulator.sft_midpoint_indices] - simulator.reference_offset
        first = config.manifest()["first_bin_center_hz"]
        bins = torch.empty((len(coordinates), 2, config.time_bins), device=device, dtype=torch.int32)
        for detector, name in enumerate(simulator.config.detectors):
            delay, rate = simulator.barycentric_response_at_sfts(name, alpha, delta)
            for start in range(0, len(coordinates), chunk_size):
                chunk = coordinates[start:start + chunk_size]
                directions = torch.arange(start, start + len(chunk), device=device) // len(trials)
                intrinsic = chunk[:, 2:3] + chunk[:, 3:4] * (offsets + delay[directions])
                observed = intrinsic * rate[directions]
                bins[start:start + len(chunk), detector] = ((observed - first) * config.tsft).round()
        search = cls(bins, config.frequency_bins, width=width, chunk_size=chunk_size)
        search.coordinates = coordinates
        return search

    def best_track(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one maximum and its first winning track index per observation."""
        validate_inputs(inputs)
        if not len(inputs) or inputs.shape[-2:] != (self.bins.shape[2], self.frequency_bins):
            raise ValueError("track bank and input geometry differ")
        if inputs.device != self.bins.device:
            raise ValueError("move the track bank and inputs to the same device")
        power = inputs[:, :, 0].square() + inputs[:, :, 1].square()
        if self.width == 3:
            power = 3 * nn.functional.avg_pool1d(
                power.flatten(0, 2).unsqueeze(1), 3, stride=1, padding=1).reshape_as(power)
        flat = power.flatten(1)
        offsets = torch.arange(self.bins.shape[1] * self.bins.shape[2], device=power.device)
        best = power.new_full((len(inputs),), -torch.inf)
        winners = torch.zeros(len(inputs), dtype=torch.long, device=power.device)
        for start in range(0, len(self.bins), self.chunk_size):
            centers = self.bins[start:start + self.chunk_size].flatten(1)
            indices = centers + offsets * self.frequency_bins
            values, positions = flat[:, indices].sum(dim=-1).max(dim=1)
            winners = torch.where(values > best, positions + start, winners)
            best = torch.maximum(values, best)
        return best, winners

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.best_track(inputs)[0]
