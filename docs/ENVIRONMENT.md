# Running in a separate environment

The historical scientific container uses Python 3.10.14, NumPy 1.26.4,
Matplotlib 3.10.9 and PyTorch 2.5.1+cu124. All companion studies run on CPU.
The CUDA toolkit is not used. PyTorch is needed only to read the saved observed-gap
score tensors; the other studies use NumPy arrays and JSON/CSV summaries.

Do not change a shared system Python installation. Create an isolated environment
or use a compatible container. Exact PNG checks also depend on Matplotlib's
fonts and rendering libraries; PDF bytes can change with creation metadata.

For an existing compatible Singularity/Apptainer image, supply your own paths:

```bash
export CW_IMAGE=/absolute/path/to/lalsuite-gpu-v3.sif
export CW_COMPANION=/absolute/path/to/this/repository
export CW_OUTPUT=/absolute/path/to/a/new/output-parent
mkdir "$CW_OUTPUT"
cd /tmp
singularity exec --containall --no-home --cleanenv \
  --bind "$CW_COMPANION:/bundle:ro" --bind "$CW_OUTPUT:/out" --pwd /out \
  "$CW_IMAGE" env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  /opt/envs/GW/bin/python -B /bundle/reproduce.py run all --output /out/results
```

The repository is mounted read-only and the research workspace is not mounted.
This tests whether the chosen inputs suffice without hidden dependencies. The
image is not included here and has no approved public download URL yet.

## Validation on 16 November 2026

All six recipes passed in the contained Python 3.10.14 environment above and
in a newly created Python 3.11.5 virtual environment with packages installed
from the documented indexes. The latter used CPU-only PyTorch 2.5.1+cpu and
required no LALSuite installation, container, checkpoint or GPU. It ran from
outside the repository. The contained test additionally hid the original
workspace behind a read-only bundle mount.

Both environments passed the existing numerical and PNG equality checks.
The 15 repository tests also passed in the new environment. The host's system
Python 3.10 lacked `ensurepip`, so the fresh-environment test used Python 3.11;
no system packages were changed.

`requirements-cpu-python311.txt` records the complete installed dependency set
for that clean test. To use it, create a Python 3.11 environment, install
`torch==2.5.1` from the official CPU index as described in the README, then run
`python -m pip install -r requirements-cpu-python311.txt`. The shorter
`requirements-plot.txt` remains the core dependency specification. Platform and
font differences can affect exact image equality; report such failures with
the environment and reproduction logs.
