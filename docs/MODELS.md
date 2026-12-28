# Input representation and detection scores

Each detector contributes 224 short Fourier transforms (SFTs) of 1800 s
each. We retain 512 frequency bins near 500 Hz. The two quadratures carry
both the power and the phase of each complex coefficient. A third channel
records whether the detector was observing at that time.

`pack_inputs` places the H1 and L1 data in a `2 × 3 × 224 × 512` tensor
(detector, channel, time, frequency). A missing SFT keeps its time slot
with both quadratures and the validity flag set to zero. The caller supplies
normalized coefficients. For training we use the simulated one-sided
noise power spectral density and a Tukey window with parameter 0.001.

## ResNet-50

Each detector has its own ResNet-50 branch. We train the branches together
and compare two ways of combining their final feature maps.

With `readout="global_mean"`, each branch averages over time and frequency.
A classifier then combines the two detector outputs. A narrow signal may
contribute to only a few frequency locations, so averaging across the band
can dilute its contribution.

With `readout="frequency_max"`, we average over time and keep 16 frequency
locations. At each location the same classifier combines the two detectors.
`model.frequency_scores(inputs)` returns all 16 scores from one pass through
the network. `model(inputs)` returns the largest score for each observation.

## ViT-BASE

ViT-BASE adapts the continuous-wave transformer of Joshi and Prix. It
examines ten frequency bins at a time. Each patch spans two SFTs and four
bins, with a stride of two along each axis. The projection combines all
six detector channels into 512 features per patch. Four transformer layers
relate patches across the observation, each with 16 attention heads and a
512 → 256 → 512 feedforward network.

The classifier averages the resulting features over patches and passes
them through a 64-unit hidden layer to obtain one score. Sliding the window
by one bin at a time gives 503 scores. The largest sets the band score.

## Reference statistics and calibration

The ten-bin power statistic sums normalized power across detectors, time and
each frequency window, then takes the maximum across the same 503 windows.
Use `BandPower()(inputs)` for this reference.
Coherent references additionally use a phase model: supplied-parameter filtering
evaluates one specified template, and blind WEAVE maximizes over its bank.

Every detection threshold is calibrated on the complete search statistic.
This accounts for noise maxima introduced by frequency scanning or template
trials. See [scientific conventions](SCIENCE.md) for the calibration populations
and uncertainty definitions.

## Track-following power

At a given time a signal may occupy only a small part of the stationary
window. For each trial sky position, reference frequency and spin-down,
`TrackPower` follows the nearest Fourier bin in each detector. It sums the
power along that trajectory and takes the largest sum over the bank.
The sum uses no phase information between SFTs. In the four-segment WEAVE
search, the phase model connects SFTs within each 28-hour segment.

```python
from cwbench import TrackPower
from cwbench.benchmark import Benchmark
from cwbench.data import GaussianStream

stream = GaussianStream(Benchmark(), seed=4701)
inputs = stream.signal_batch(1, depth=11.)
search = TrackPower.from_stream(stream, sky_points=8)
scores, winners = search.best_track(inputs)
print(scores, search.coordinates[winners])
print(search.bins[winners].shape)
```

The coordinates are right ascension and declination in radians, frequency
in Hz at the observation midpoint, and spin-down in Hz/s. The returned
track maximizes the statistic; several templates can select the same bins.
Ties go to the first. Use the actual validity mask to omit missing times
when plotting the track.

The full bank uses 1024 Fibonacci sky directions, 181 half-bin frequencies
and three spin-downs including the endpoints (556,032 tracks). Its stored
indices occupy about 950 MiB. Build the bank once per geometry and reuse it
across noise and injection draws. The example reduces the sky coverage
for speed. Changing the grid or using `width=3` requires fresh calibration.

For a custom bank, pass integer bin centers of shape
`[trial, 2, time]` to `TrackPower(bins, frequency_bins=512)`. Bin zero
is the first retained bin. All selected bins must fit the input band.
The search uses the same packed inputs and `evaluate` interface as the
networks. The [WEAVE guide](WEAVE.md) shows how to share one observation.

The [library guide](LIBRARY.md) shows how to construct both architectures,
train on fresh injections and measure recovery. See [release coverage](RELEASE.md)
for the status of the paper weights and the distributed training runs.
