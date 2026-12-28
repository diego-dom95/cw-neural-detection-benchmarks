from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from pytorch_cw.allsky import AllSkyConfig
from pytorch_cw.sft_windows import validate_sft_window


@dataclass(frozen=True)
class Benchmark:
    """Two-detector 500 Hz all-sky benchmark. Set both window fields for rectangular SFTs."""

    version: str = "cwbench-v1"
    start_time: float = 1200300463.0
    time_bins: int = 224
    frequency_bins: int = 512
    tsft: float = 1800.0
    reference_frequency: float = 500.0
    source_bandwidth: float = 0.05
    minimum_spindown: float = -1.0e-10
    maximum_spindown: float = 0.0
    sqrt_sx: float = 1.0e-23
    sample_rate: float = 1.0
    baseband_center: float = 0.25
    false_alarm_probability: float = 0.01
    sft_window: str = "tukey"
    sft_window_parameter: float = 0.001

    def __post_init__(self) -> None:
        validate_sft_window(self.sft_window, self.sft_window_parameter)
        numbers = (self.start_time, self.tsft, self.reference_frequency,
                   self.source_bandwidth, self.minimum_spindown,
                   self.maximum_spindown, self.sqrt_sx, self.sample_rate,
                   self.baseband_center, self.false_alarm_probability)
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("benchmark values must be finite")
        if any(type(value) is not int or value <= 0 for value in
               (self.time_bins, self.frequency_bins)):
            raise ValueError("time and frequency bin counts must be positive integers")
        if min(self.tsft, self.reference_frequency, self.source_bandwidth,
               self.sqrt_sx, self.sample_rate, self.baseband_center) <= 0:
            raise ValueError("physical scales must be positive")
        if self.minimum_spindown > self.maximum_spindown:
            raise ValueError("invalid spin-down interval")
        if not 0 < self.false_alarm_probability < 1:
            raise ValueError("false-alarm probability must lie in (0, 1)")
        samples = self.tsft * self.sample_rate
        if not math.isclose(samples, round(samples)):
            raise ValueError("SFT length must contain an integer number of samples")
        first, stop = self.crop_bins
        if first <= 0 or stop >= int(round(samples)) // 2 + 1:
            raise ValueError("frequency crop reaches DC or Nyquist")
        if self.source_bandwidth >= self.frequency_bins / self.tsft:
            raise ValueError("source band must leave detector-frame guard bandwidth")

    @property
    def duration(self) -> float:
        return self.time_bins * self.tsft

    @property
    def crop_bins(self) -> tuple[int, int]:
        first = round(self.baseband_center * self.tsft) - self.frequency_bins // 2
        return first, first + self.frequency_bins

    @property
    def heterodyne_frequency(self) -> float:
        return self.reference_frequency + self.source_bandwidth / 2 - self.baseband_center

    def simulator_config(self) -> AllSkyConfig:
        return AllSkyConfig(
            start_time=self.start_time, duration_seconds=self.duration,
            tsft=self.tsft, sample_rate=self.sample_rate,
            reference_frequency=self.reference_frequency,
            search_bandwidth=self.source_bandwidth,
            minimum_spindown=self.minimum_spindown,
            maximum_spindown=self.maximum_spindown,
            baseband_center=self.baseband_center,
            number_frequency_bins=self.frequency_bins,
            center_signals_in_band=False, sqrt_sx=self.sqrt_sx,
            sft_window=self.sft_window, sft_window_parameter=self.sft_window_parameter,
        )

    def manifest(self) -> dict:
        config = asdict(self)
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        first, stop = self.crop_bins
        return {
            "config": config, "sha256": digest,
            "detectors": ["H1", "L1"],
            "channels_per_detector": ["real", "imaginary", "validity"],
            "duration_seconds": self.duration,
            "reference_epoch_gps": self.start_time + self.duration / 2,
            "bin_width_hz": 1 / self.tsft,
            "nominal_input_bandwidth_hz": self.frequency_bins / self.tsft,
            "first_bin_center_hz": self.heterodyne_frequency + first / self.tsft,
            "last_bin_center_hz": self.heterodyne_frequency + (stop - 1) / self.tsft,
            "fixed_heterodyne_hz": self.heterodyne_frequency,
            "window": {"type": self.sft_window, "parameter": self.sft_window_parameter,
                       "normalization": "unit mean-square; physical SFT = dt * FFT(w * strain)"},
        }
