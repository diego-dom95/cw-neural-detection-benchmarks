# Running a blind WEAVE search

[WEAVE](https://arxiv.org/abs/1804.03392) searches a bank of sky positions,
frequencies and spin-downs. A coherent search follows the predicted phase
over 112 h, including any interruptions in the data. The semicoherent
search follows the phase within each of four 28-hour segments. It averages
the four values of the matched-filter statistic 2ℱ for each trial source,
so the phase can differ between segments.

The [example](../examples/weave.py) runs the LALSuite executables
`lalpulsar_WeaveSetup` and `lalpulsar_Weave`. Start in the repository root
with the [simulation environment](LIBRARY.md#inject-signals-and-train)
and install the FITS reader:

```bash
python -m pip install ".[weave]"
command -v lalpulsar_WeaveSetup
command -v lalpulsar_Weave
```

Both executables, the LAL Python bindings and the Earth and Sun DE405 files
must be available. A CUDA-enabled LALSuite build may initialize CUDA even
with the CPU resampling method. Expose a compatible GPU (e.g. Apptainer
`exec --nv`) with such a build. Use a CPU LALSuite build for a CPU-only host.

## Try one sky patch

Choose new output directories. The default searches patch 0 of 1024 in
Gaussian noise alone. Use `--prepare-only` to stop after exporting SFTs
and computing the metric setup. Each executable has a 300 s timeout per call.

```bash
python examples/weave.py /tmp/cw-noise --patch 0
python examples/weave.py /tmp/cw-coh --schedule gapped --depth 20 --seed 4701 --method ResampCUDA
python examples/weave.py /tmp/cw-semi --schedule gapped --depth 20 --seed 4701 --method ResampCUDA --segments 4
```

The last two commands use the same noise, source and observing times.
The source may fall outside patch 0, so use this run to check the
exported data and the search commands. A detection test requires a
threshold calibrated over the sky area searched.
For CPU resampling omit `--method ResampCUDA`.

| Setting | Complete, coherent | Gapped, coherent | Gapped, four segments |
|---|---|---|---|
| Observed SFTs per detector | 224 | 145 | 145 |
| Maximum grid mismatch | 0.1 | 0.2 | 0.2 on both grids |
| Interpolate between grids | No | No | Yes |

The example also accepts four segments on complete data at mismatch 0.2.
Keep the mismatch fixed when interpreting a change in sensitivity as an
effect of observing gaps. With interpolation off, LALSuite uses
`--semi-max-mismatch` for the single grid and forbids `--coh-max-mismatch`.
The search covers 500–500.05 Hz and −10⁻¹⁰ to 0 Hz/s with default boundary
padding, so the reported maximum can lie just beyond a nominal boundary.

## Inspect the observation and the result

- `settings.json` records the observation, bank and seed. Each log begins
  with the exact LALSuite command. The setup file holds the segment list
  and metric.
- `H1.sft` and `L1.sft` contain physical rectangular SFTs. The example
  reverses the normalization and heterodyne phase convention of the simulator.
  We supply 128 additional bins on each side to allow for the frequency
  range WEAVE reads at the band edges. All 768 bins come from the same simulation.
- `inputs.pt` holds the central 512 bins for the neural and power searches.
  The gapped example transfers the relative times of schedule A from the
  [observing masks](../studies/gap_encoding/inputs/manifest.json) to the
  benchmark epoch. These are simulated data. Missing times have zero
  quadratures in the tensor and no SFT in the LAL files.
- Each `patch-*.fits` contains a loudest candidate. The script checks that
  its mean agrees with the segment statistics. `result.json` gives the
  search scope, number of patches, winning coordinates and 2F values.

Compare the saved input with the power statistics:

```python
import torch
from cwbench import BandPower, TrackPower
from cwbench.benchmark import Benchmark
from cwbench.data import GaussianStream

inputs = torch.load("/tmp/cw-coh/inputs.pt", weights_only=True)
config = Benchmark(sft_window="rectangular", sft_window_parameter=0.)
search = TrackPower.from_stream(GaussianStream(config), sky_points=8)
print(BandPower()(inputs), search.best_track(inputs))
```

For a trained network matching this geometry, use `model.eval()` and
`model(inputs)` under `torch.no_grad()`. The constant-validity ViT test
uses a copy with `vit_inputs = inputs.clone()` followed by
`vit_inputs[:, :, 2].fill_(1)`. Keep the original mask for ResNet-50.

## Full sky

Estimate time and storage from one patch before running the full bank.
The following command runs all 1024 patches **sequentially** for one noise
observation. It can take hours. It keeps each log and FITS file, and only
writes a final result if every patch succeeds.

```bash
python examples/weave.py /tmp/cw-full-noise --all-sky --schedule gapped --method ResampCUDA
```

The detection statistic is the largest mean 2ℱ across the entire bank.
For a sensitivity curve, repeat the full search with fresh seeds for
calibration noise, held-out noise and injections. Calibrate each search
configuration separately with `cwbench.calibrate_threshold`, then count
strict exceedances with `cwbench.count_exceedances`. Only compare recovered
fractions after checking the held-out false alarms. The
[saved-result recipe](COVERAGE.md) reads earlier results without running a
new template bank.
