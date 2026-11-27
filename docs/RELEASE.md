# Available functionality

| Task | Availability |
|---|---|
| Reproduce the twelve paper figures | Seven CPU recipes, accessible through `reproduce.py`. |
| Export Tables II and III | Numerical CSVs from `extended_results`; the two Table II populations are exported separately. |
| Reconstruct detection decisions | Supported where saved scores are included, as specified in the [figure index](COVERAGE.md). |
| Inspect numerical validation and supplementary controls | Linked in the [evidence guide](EVIDENCE.md). |
| Load trained networks and run fresh injections | Model code, checkpoints and inference interface are being prepared. |
| Repeat training | Training configurations and a compatible simulator dependency remain to be packaged. |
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
