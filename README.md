# Continuous-wave neural detection benchmarks

Code and results accompanying **A systematic comparison of neural-network
methods for continuous gravitational-wave detection**, by Diego Dominguez,
Seiya Sasaoka, Kentaro Somiya and Hirotaka Takahashi.

We compare ResNet-50 and a vision transformer adapted from Joshi and Prix
(ViT-BASE) on the same two-detector search problem: 4.67 days of simulated
continuous gravitational waves in Gaussian noise. An accumulated-power statistic
and coherent matched-filter searches provide reference sensitivities. The
experiments examine training budget, frequency readout, signal modulation and
missing observations, including gaps drawn from O3 observing schedules.

This repository reproduces the paper's twelve figures and exports the numerical
results in Tables II and III. It includes supporting data and validation records.
The current commands analyze saved results; model inference and training
interfaces are still being prepared.

## Explore the findings

Start with the [guided results notebook](notebooks/results_tour.ipynb): all twelve
paper figures, selected supplementary plots, and explanations of the physical
questions and conclusions. It includes saved outputs for reading without running
code. An [HTML copy](notebooks/results_tour.html) can be downloaded and opened in a
browser. See the [tour guide](notebooks/README.md) to run or regenerate it.

## Installation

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

Choose a new output directory outside the repository. Each command writes plots,
numerical outputs and a record of its checks. The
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
