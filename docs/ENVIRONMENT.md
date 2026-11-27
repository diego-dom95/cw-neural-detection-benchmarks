# Installation and execution

The analysis has been tested with Python 3.10 and 3.11, NumPy 1.26.4,
Matplotlib 3.10.9 and PyTorch 2.5.1. PyTorch reads saved score tensors; all
recipes run on CPU.

## Python environment

Follow the installation commands in the [README](../README.md).
`requirements-plot.txt` specifies the plotting dependencies;
`requirements-cpu-python311.txt` records the complete tested Python 3.11
environment. Install the CPU build of PyTorch before installing either file.

```bash
python reproduce.py verify
python -m unittest discover -s tests -p 'test_*.py' -v
python reproduce.py run all --output /tmp/cw-paper-results
```

Each output directory must be new. Tests cover file integrity, numerical
consistency and output-path safety. Reproduction commands also compare plots
with reference PNGs. Exact pixels depend on fonts and rendering libraries;
if a comparison fails, retain the log and the package versions recorded in
`REPRODUCTION.json`. PDF creation metadata can vary between runs.

## Apptainer and Singularity

A container is optional for these CPU analyses. For simulation and LALSuite
work, the separate toolkit provides a
[container definition and build instructions](https://github.com/diego-dom95/pytorch_cw/tree/main/containers).
That definition builds a reduced replacement for the original research image.
A fresh build of the public recipe has not yet been validated against this
companion's full test suite.

To use an existing image with the required Python packages, set its location
and the path to Python inside it:

```bash
export CW_IMAGE=/path/to/analysis.sif
export CW_PYTHON=/path/inside/image/to/python
export CW_REPO="$PWD"
export CW_OUTPUT=/tmp/cw-container-output
mkdir "$CW_OUTPUT"
apptainer exec --containall --no-home --cleanenv \
  --bind "$CW_REPO:/bundle:ro" --bind "$CW_OUTPUT:/out" --pwd /out \
  "$CW_IMAGE" env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  MPLCONFIGDIR=/out/matplotlib "$CW_PYTHON" \
  /bundle/reproduce.py run all --output /out/results
```

Use `singularity` in place of `apptainer` where appropriate. The read-only
repository mount keeps generated files in the output directory.
