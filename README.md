# Continuous-wave neural detection benchmarks

Reproduce selected figures and tables for **A systematic comparison of
neural-network methods for continuous gravitational-wave detection**.
Repository: [diego-dom95/cw-neural-detection-benchmarks](https://github.com/diego-dom95/cw-neural-detection-benchmarks).

This initial companion provides six CPU-only recipes covering eight figures and
two tables in the manuscript. It includes the selected results, analysis code
and reference outputs needed to reproduce those displays. Checkpoint inference
and training commands are planned separately. See [coverage](docs/COVERAGE.md)
for the status of all 32 manuscript displays and [release work](docs/RELEASE.md)
for the remaining tasks. A reuse license has not yet been assigned; licensing
for code, figures and result data is pending.

The paper compares residual networks, a vision transformer adapted from
Joshi and Prix, and reference statistics for isolated continuous waves in
Gaussian noise. One search covers the full two-detector input band. The
gap studies use observed O3 sampling schedules with simulated Gaussian noise.

## Start here

Python 3.10 and the packages in `requirements-plot.txt` reproduce the saved-result
plots. These commands need no GPU, checkpoint, ephemerides, detector strain,
cluster account or copy of the original research workspace:

```bash
python reproduce.py list
python reproduce.py verify
python reproduce.py run sensitivity --output /tmp/cw-sensitivity-results
python reproduce.py run all --output /tmp/cw-paper-results
```

Choose a new output directory outside this repository. Existing results are
never overwritten. Each study writes figures, numerical outputs where supported,
and a `REPRODUCTION.json` receipt. The top-level receipt and logs record failures
as well as successes. Run with normal Python settings, without `-O`.

Use an isolated environment for installation:

```bash
python3.10 -m venv /tmp/cw-paper-env
/tmp/cw-paper-env/bin/python -m pip install -r requirements-plot.txt
/tmp/cw-paper-env/bin/python reproduce.py run all --output /tmp/cw-paper-check
```

For a CPU-only PyTorch installation, first install `torch==2.5.1` using
`python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1`
inside the environment. Then install the remaining pinned requirements above.
PyTorch is used only to read saved score tensors in the observed-gap recipe.

The dependency file records the validated numerical/plotting versions. It is not
a complete platform lock or a guarantee of identical pixels with different fonts
and system libraries. `docs/ENVIRONMENT.md` describes the container check.

## What each command answers

| Study | Physical question | Computation repeated here |
|---|---|---|
| `sensitivity` | How do frequency readout and architecture change detection probability? | Check archived counts and intervals; reproduce the main curves and table. |
| `phase_spin` | Do signal phase and frequency drift affect recovery? | Reduce saved bootstrap draws and replot the two current manuscript figures. |
| `coherent_reference` | What is recovered by a blind coherent search and by supplied-parameter filtering? | Recalculate neural thresholds/recovery from saved scores; verify supplied-parameter recovery and plot archived WEAVE results. |
| `fixed_snr` | Does source geometry matter at equal received network SNR? | Check archived evidence and reproduce profiles and sky maps. |
| `gap_encoding` | How does the representation of missing observations affect recovery? | Reproduce the confirmed validity-channel comparison and its numerical table. |
| `observed_gaps` | How do actual observing schedules change recovery in Gaussian noise? | Recompute 24 thresholds/false-alarm fractions and 96 recovery points; reproduce the FAP table, current single-carrier layouts and historical four-panel plot. |

`docs/COVERAGE.md` lists **every display in the manuscript snapshot**, including
those still awaiting packaging. The additional 534-Hz observed-gap layout belongs
to the technical record and is not counted as a current manuscript figure.

## Repository structure

```text
reproduce.py             Single command-line entry point
studies.json             Study names, scope and current manuscript labels
studies/<name>/inputs/   Selected saved results and audit receipts
studies/<name>/code/     Frozen scientific exporters
studies/<name>/expected/ Reference plots/tables for verification
docs/                   Scientific conventions, coverage and release checklist
tests/                  Offline safety and export tests
MANIFEST.json            File sizes and SHA-256 integrity checks
```

Historical experiment names occur inside provenance records so results can be
traced. Paths starting with `workspace:/` identify archived research locations;
users do not need those directories. [Metadata export](docs/METADATA.md) explains
the path normalization and preservation of scientific inputs. Frozen exporters
run with redirected paths; any manuscript-copy operations go into the fresh
output directory. No command edits a manuscript or launches training.

## Relationship to `pytorch_cw`

The separate [pytorch_cw toolkit](https://github.com/diego-dom95/pytorch_cw)
contains simulation, coherent statistics and data-acquisition utilities.
This companion contains paper-specific analysis. Saved-result plotting does
not import or duplicate the toolkit. A compatible pinned toolkit revision,
model/checkpoint release and portable evaluation/training commands remain
future release stages. Do not interpret figure reproduction as fresh-injection
validation or repetition of training.

Run the included tests with:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Read `docs/SCIENCE.md` for calibration and uncertainty conventions and
`docs/RELEASE.md` for remaining coverage, privacy, licensing and citation work.

The package excludes the separate Kalman, Mamba and parameter-coverage projects,
private manuscript sources, detector frames, SFT archives and cluster credentials.
