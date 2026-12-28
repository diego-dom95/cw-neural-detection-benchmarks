# Searching a frequency band with cwbench

A search takes the short Fourier transforms (SFTs) of one H1/L1 observation
and returns one score for the entire frequency band. Train a new classifier
or load your own weights. For the numerical results already in
this repository, use the [saved scores and plots](COVERAGE.md).

## Prepare an observation

From the repository root in a Python 3.10 or 3.11 environment:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
python -m pip install .
python -m unittest discover -s tests/library -v
```

For GPU use, install compatible CUDA builds of torch and torchvision instead.
`pack_inputs` takes complex SFTs with dimensions (batch, detector, time,
frequency). Normalize the SFTs so that the mean squared magnitude of a
noise coefficient is one. Keep missing times in place and mark them
as false in the validity mask. Packing sets the missing coefficients
to zero and adds the mask as a third channel.

```python
import torch
from cwbench import BandPower, DualDetectorCNN, FullBandViT, pack_inputs

sfts = torch.randn(1, 2, 224, 512, dtype=torch.complex64)
valid = torch.ones(sfts.shape[:3], dtype=torch.bool)
inputs = pack_inputs(sfts, valid)
with torch.no_grad():
    print(BandPower()(inputs))

resnet = DualDetectorCNN(readout="frequency_max")
vit = FullBandViT(window_batch_size=8)
```

The example computes the largest ten-bin power sum in Gaussian noise.
The networks start with random weights.
ResNet-50 can also use `readout="global_mean"`. ViT-BASE takes the largest score
over 503 overlapping windows. Reducing `window_batch_size` limits working
memory without removing any windows. See [model definitions](MODELS.md).

## Inject signals and train

Install the [pytorch_cw simulator](https://github.com/diego-dom95/pytorch_cw)
in an environment with LALSuite Python bindings and the DE405 Earth and Sun
ephemerides. Set `LALPULSAR_DATADIR` if they are outside the standard LALSuite
directories. The simulator's [Apptainer recipe](https://github.com/diego-dom95/pytorch_cw/tree/main/containers)
provides these prerequisites. An ordinary PyTorch installation suffices for
the tensor example above.

For an existing environment with LALSuite, the following commands select the
simulator source used for the compatibility check:

```bash
python -m pip install "pytorch-cw @ git+https://github.com/diego-dom95/pytorch_cw.git@4fd23035bb3cd4f94435087fa6b415e69201a49b"
python -m pip install ".[simulation]"
python examples/train_and_evaluate.py /tmp/cw-resnet --model resnet
python examples/train_and_evaluate.py /tmp/cw-mean --model resnet-mean
python examples/train_and_evaluate.py /tmp/cw-vit --model vit
```

Use a new output directory for each run. Add `--device cuda` to use a GPU.
Each training batch contains equal numbers of noise observations and
observations with an injected signal. After four updates on 16 SFTs and
320 frequency bins, the example scores the same fresh observations with
the classifier and the ten-bin power sum. Check `results.json` for the
threshold and detection counts, and `*_scores.pt` for individual scores.
With just eight noise observations for calibration, the 1% threshold is
the largest noise score. Use larger samples to estimate sensitivity.

Add `--track-sky 8` to try a small [track bank](MODELS.md#track-following-power)
on the same evaluation draws. Use `--full-band` for 224 SFTs and 512 bins;
this changes the geometry only. Set `--steps` and `--batch-size` to change
the training budget. The example still uses small validation samples.
The [WEAVE example](WEAVE.md) exports a separate rectangular-window observation
that both power statistics and full-size classifiers can read.

To reload the example ResNet, use the matching architecture and readout:

```python
import torch
from cwbench import DualDetectorCNN

model = DualDetectorCNN(readout="frequency_max")
saved = torch.load("/tmp/cw-resnet/selected.pt", map_location="cpu", weights_only=True)
model.load_state_dict(saved["model_state_dict"], strict=True)
model.eval()
```

For the example transformer use `FullBandViT(time_bins=16)`. The number of
time steps determines the size of its learned position embedding.

## Training on the benchmark geometry

The following example trains ResNet-50 on one million observations.
For a shorter run, reduce the training and validation counts together.
For ViT-BASE use
`FullBandViT().to(device)` and `validation_interval=3125`. A smaller
`window_batch_size` reduces the memory needed to scan each band.

```python
import torch
from cwbench import BandPower, DualDetectorCNN, FullBandViT, evaluate, fit
from cwbench.benchmark import Benchmark
from cwbench.data import GaussianStream

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(4701)
stream = GaussianStream(Benchmark(), device=device, seed=4701)
model = DualDetectorCNN(readout="frequency_max").to(device)
history = fit(model, stream, steps=31250, batch_size=32, validation_interval=250,
              validation_seed=681001, calibration_count=4096, noise_count=2048,
              signal_count=512, evaluation_batch_size=8, checkpoint="selected.pt")

for statistic in (model, BandPower()):
    results, scores = evaluate(statistic, stream, [8., 9., 10., 11., 15.],
                               calibration_count=8192, noise_count=8192,
                               signal_count=2048, batch_size=8, seed=781001)
    print(results["noise"], results["signals"]["11.0"])
```

`fit` restores the selected model in evaluation mode. Each call to
`evaluate` repeats the simulation from the specified seeds without advancing
the training stream. The output includes the threshold, held-out false alarms,
recovery counts and raw scores. Each method gets its own threshold.

## Comparing searches

- `cwbench.benchmark.Benchmark()` selects 224 half-hour SFTs and 512 bins
  near 500 Hz, with a Tukey window of parameter 0.001. For the rectangular
  controls, set `sft_window="rectangular", sft_window_parameter=0.0`.
- `cwbench.data.GaussianStream` draws fresh noise and isolated CW signals.
  A custom generator can supply the same `batch`, `noise_batch` and
  `signal_batch` methods, a torch `generator` and a benchmark defining the
  false-alarm probability.
- `cwbench.training.fit` accepts a PyTorch module returning one logit per
  observation. It cycles batches through depths 3, 5, 8 and 11. Adam minimizes
  binary cross entropy. The checkpoint with the largest mean validation
  recovery is retained. If two checkpoints tie, the earlier one is kept.
- `cwbench.evaluate` calibrates each search on noise **after** its frequency
  maximum. It reports independent noise exceedances and recovery as a function
  of depth. Use the same seed and batch size across methods to pair the
  observations. Each evaluation uses three consecutive seeds starting at
  `seed`; keep training, validation and final evaluation seeds disjoint.
  Retain both the scores and the thresholds when comparing methods.

The original full runs used a global batch of 32 for 31,250 steps. ResNet
validated every 250 steps and ViT every 3,125. The models used synchronized
multi-GPU training. The single-device loop is intended for new experiments;
its results can differ from the archived runs. [Release coverage](RELEASE.md)
distinguishes those experiments from the examples.
