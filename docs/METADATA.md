# Data provenance

Run `python reproduce.py verify` to check the published numerical data against
the file sizes and SHA-256 checksums in `MANIFEST.json`. These data include
scores, bootstrap samples, numerical summaries and the observing masks in
the two gap studies. The masks determine which SFTs enter each search.

Git tracks the code, documentation, notebooks and figures. Editing them
requires no change to the data manifest. Each analysis records its numerical
checks and software versions in `REPRODUCTION.json`.

The phase/spin recipe checks its recomputed numerical summary exactly. Its PNG
comparison permits at most 0.005% of colour-channel values to differ, with a mean
absolute difference of at most 0.00002 on the [0, 1] intensity scale. These bounds
allow sparse rendering differences across machines; image dimensions must match.
The receipt records the measured differences and whether pixels were identical.
For exact image comparison, run that recipe directly with `--strict-rendering`.
Other recipes retain their exact image checks. These rendering checks supplement
the separate checks of scientific values and input-file integrity.

Source-to-export records are stored in `PUBLIC_EXPORT.json` and
`studies/extended_results/EXPORT.json`. Numerical data are preserved; metadata
paths containing private directory prefixes have been normalized. A path
starting with `workspace:/` identifies an original research location and needs
no corresponding directory on the reader's machine.

Some original data files contain identifiers for the software or settings
used to generate them. These historical records do not enter the checks
on the current software. See [COVERAGE.json](COVERAGE.json) for the
manuscript version and [the preview index](../notebooks/assets/previews.json)
for the source of each supplementary plot.
