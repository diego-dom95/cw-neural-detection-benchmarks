from __future__ import annotations

import math
from pathlib import Path

import torch

from pytorch_cw.allsky import PyTorchAllSkySimulator

from .benchmark import Benchmark
from .inputs import pack_inputs


class GaussianStream:
    """Simulate isolated continuous waves in Gaussian noise on a fixed frequency band."""

    def __init__(self, benchmark: Benchmark, device: str = "cpu", seed: int = 1701,
                 ephemeris_directory: str | Path | None = None) -> None:
        self.benchmark = benchmark
        self.simulator = PyTorchAllSkySimulator(benchmark.simulator_config(), device=device,
                                               ephemeris_directory=ephemeris_directory)
        self.generator = torch.Generator(device=self.simulator.device).manual_seed(seed)

    @torch.no_grad()
    def noise_batch(self, count: int) -> torch.Tensor:
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        noise = self.simulator.generate_whitened_noise(
            (count, 2, self.benchmark.time_bins, self.benchmark.frequency_bins),
            generator=self.generator)
        valid = torch.ones(noise.shape[:3], dtype=torch.bool, device=noise.device)
        return pack_inputs(noise, valid)

    @torch.no_grad()
    def signal_batch(self, count: int, depth: float) -> torch.Tensor:
        if type(count) is not int or count <= 0 or not math.isfinite(depth) or depth <= 0:
            raise ValueError("count and depth must be positive and finite")
        parameters = self.simulator.sample_parameters(count, depth=depth, generator=self.generator)
        signal, metadata = self.simulator.generate_signal_sfts(parameters, whiten=True)
        tracks = metadata["expected_track"]
        if torch.any((tracks < self.simulator.frequencies[0]) |
                     (tracks > self.simulator.frequencies[-1])):
            raise RuntimeError("signal midpoint track leaves the input band")
        inputs = self.noise_batch(count)
        inputs[:, :, 0] += signal.real.to(inputs.dtype)
        inputs[:, :, 1] += signal.imag.to(inputs.dtype)
        return inputs

    def batch(self, batch_size: int, depth: float) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 2 or batch_size % 2:
            raise ValueError("balanced batches require a positive even size of at least two")
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("depth must be positive and finite")
        with torch.no_grad():
            parameters = self.simulator.sample_parameters(
                batch_size // 2, depth=depth, generator=self.generator)
            signal, metadata = self.simulator.generate_signal_sfts(parameters, whiten=True)
            first, last = self.simulator.frequencies[0], self.simulator.frequencies[-1]
            tracks = metadata["expected_track"]
            if torch.any((tracks < first) | (tracks > last)):
                raise RuntimeError("signal midpoint track leaves the input band; refusing to train")
            noise = self.simulator.generate_whitened_noise(
                (batch_size, 2, self.benchmark.time_bins, self.benchmark.frequency_bins),
                generator=self.generator)
            noise[:batch_size // 2] += signal.to(noise.dtype)
            labels = torch.zeros(batch_size, device=noise.device)
            labels[:batch_size // 2] = 1
            permutation = torch.randperm(batch_size, device=noise.device, generator=self.generator)
            valid = torch.ones(noise.shape[:3], dtype=torch.bool, device=noise.device)
            return pack_inputs(noise, valid)[permutation], labels[permutation]
