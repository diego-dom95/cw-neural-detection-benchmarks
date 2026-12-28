# Continuous-wave neural detection benchmarks

Code and results accompanying **A systematic comparison of neural-network
methods for continuous gravitational-wave detection**, by Diego Dominguez,
Seiya Sasaoka, Kentaro Somiya and Hirotaka Takahashi.

The motion of the Earth shifts a continuous gravitational wave between
Fourier bins. Over a few days, much of the signal power can still fall
within a narrow frequency interval. How much sensitivity does a neural
search gain over summing that power, and how much does it lose compared
with a search that follows the phase?

We compare two classifiers on 112 hours of simulated Hanford and Livingston
data near 500 Hz: a residual convolutional network (ResNet-50) and a vision
transformer adapted from Joshi and Prix (ViT-BASE). Each search returns one
score for the band. We set a separate threshold for each method, targeting
a 1% false-alarm probability per band in Gaussian noise. In the gap studies
we use observing times from O3 and keep the noise Gaussian.

## Run a search

The [`cwbench` package](src/cwbench) provides both networks, a training loop
for one CPU or GPU, and two ways to sum power. The examples generate new
observations with [pytorch_cw](https://github.com/diego-dom95/pytorch_cw).
You can train from scratch or load your own weights.

| Goal | Guide |
|---|---|
| Train a classifier and measure its detection probability | [Installation and first run](docs/LIBRARY.md) |
| Score short Fourier transforms (SFTs) or inspect the loudest frequency track | [Neural and power statistics](docs/MODELS.md) |
| Compare coherent WEAVE with four 28-hour segments on the same observation | [LALSuite example](docs/WEAVE.md) |

## Results from the paper

The [notebook](notebooks/results_tour.ipynb) follows the comparison from
training and frequency selection to the effects of spin-down and missing
observations. You can read the saved plots in the notebook, download the
[HTML version](notebooks/results_tour.html), or [run it locally](notebooks/README.md).

The commands below regenerate twelve figures and Tables II and III from
saved scores and summaries. Figure numbers follow the [27 November 2026
manuscript](docs/COVERAGE.md). The original network weights are not included.

### Installation for saved results

Use Python 3.10 or 3.11 in a virtual environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -r requirements-plot.txt
```

All plotting and analysis commands run on CPU. See the
[environment guide](docs/ENVIRONMENT.md) for dependencies and container options.

## Reproduce the results

```bash
python reproduce.py list
python reproduce.py verify
python reproduce.py run sensitivity --output /tmp/cw-sensitivity
python reproduce.py run all --output /tmp/cw-paper-results
```

`verify` checks the [published numerical data](docs/METADATA.md).
Choose a new output directory outside the repository for each run.
`reproduce.py run` writes plots, numerical outputs and a record of its checks. The
[figure and table index](docs/COVERAGE.md) identifies the recipe for each result.

| Study | Recipes |
|---|---|
| Training budget and independent training runs | `extended_results` |
| Frequency readout and architecture comparison | `sensitivity`, `extended_results` |
| Coherent references and temporal-phase dependence | `coherent_reference`, `phase_spin` |
| Carrier frequency, spin-down and source selection | `extended_results`, `phase_spin`, `fixed_snr` |
| Observing gaps and input encoding | `extended_results`, `observed_gaps`, `gap_encoding` |

## Documentation and data

- [Scientific conventions](docs/SCIENCE.md): sensitivity depth, calibration and uncertainty.
- [Models](docs/MODELS.md): input representation and complete-band detection scores.
- [Supporting evidence](docs/EVIDENCE.md): validation, controls and supplementary results.
- [Available functionality](docs/RELEASE.md): what can be reproduced and what remains to be released.

Numerical inputs and reference figures are under `studies/<name>/inputs/` and
`studies/<name>/expected/`. The separate
[pytorch_cw](https://github.com/diego-dom95/pytorch_cw) package provides the
simulation and coherent-statistic tools.

For citation and reuse conditions, see [citation information](docs/CITATION.md).
Code and data licensing is pending.
