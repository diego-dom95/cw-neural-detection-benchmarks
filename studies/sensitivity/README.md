# Principal sensitivity comparison: local reproduction

Run `python reproduce.py --output /absolute/path/to/a/new/directory`.
Requires Python 3.10+, NumPy and Matplotlib; no GPU, PyTorch, LALSuite, checkpoint or original workspace is used. The unchanged historical `make_figures.py` exporter is called with redirected paths. Its compact sizing operation is reproduced by the wrapper; the included compact script is reference source only and is never executed.

All six archived method summaries are checked against the 102-row CSV; only the four principal methods are plotted and exported as 68 CSV rows. The four native manuscript table rows and PNG pixels must match exactly. PDF metadata may change. Confidence intervals are archived conditional Wilson intervals; thresholds and raw scores are not recomputed here.

Validated environment and scientific scope are recorded in the output `REPRODUCTION.json`. Exact pixels depend on the plotting environment. Run only trusted reviewed code: hashes check integrity, not authorship. Historical provenance and redistribution rights still need review. This is a local preparation bundle; do not upload it yet.
