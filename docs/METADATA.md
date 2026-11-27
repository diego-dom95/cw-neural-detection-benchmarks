# Data provenance

`MANIFEST.json` records file sizes and SHA-256 checksums. Run
`python reproduce.py verify` to check the installed files before analysis.
Each reproduction writes a `REPRODUCTION.json` recording its inputs, checks,
outputs and software versions.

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

Historical dependency hashes inside a summary refer to its original inputs.
The export records distinguish those identities from any modified metadata.
Selected plotting functions retain their original source hashes. The manuscript
version associated with the figures is identified in `COVERAGE.json`.

Checksums detect changes relative to the supplied manifest. Obtain the package
and manifest together from a trusted repository or release.
