# Available functionality

| Task | Availability |
|---|---|
| Reproduce the twelve figures in the 27 November 2026 manuscript | Seven CPU analyses run through `reproduce.py`. |
| Export Tables II and III | Numerical CSVs from `extended_results`; the two Table II populations are exported separately. |
| Reconstruct detection decisions | Supported where saved scores are included, as specified in the [figure index](COVERAGE.md). |
| Inspect numerical validation and supplementary controls | Linked in the [evidence guide](EVIDENCE.md). |
| Score new SFTs | [cwbench](LIBRARY.md) includes both ResNet-50 readouts, the complete ViT-BASE scan, fixed and track-following power. Paper weights are not distributed here. |
| Run a blind matched-filter search | The [WEAVE example](WEAVE.md) uses LALSuite executables, with one or four segments and complete or gapped Gaussian data. |
| Train and evaluate | The example trains on one CPU or GPU with fresh simulations from pytorch_cw. The paper used several GPUs. The example covers training from scratch and excludes fine-tuning for gaps. |
| Rerun LALSuite validation | Saved comparisons are included; standalone rerun commands remain to be packaged. |

The remaining supporting material comprises the observed-schedule generation
comparison, the complete carrier-containment record, the initial validity-channel
diagnostic and raw-score reconstruction of the controlled-gap histograms.
Table I's benchmark configuration also awaits a machine-readable, code-checked
export.

Analysis recipes report whether they recalculate decisions, reduce saved
bootstrap draws or plot numerical summaries. This distinction determines which
parts of an experiment are repeated by a command. General conventions are in
[SCIENCE.md](SCIENCE.md), and file provenance is described in
[METADATA.md](METADATA.md).

Code, figure and data licensing is pending. Citation details will be updated
when a manuscript identifier and software release are available.
