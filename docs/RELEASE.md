# Publication checklist

This is the initial saved-result companion for
`https://github.com/diego-dom95/cw-neural-detection-benchmarks`.
Keep the `pytorch_cw` repository independent. Diego authorized the initial commit
and push on 17 November 2026. This authorization covers the partial saved-result
companion; code and data licensing remain pending.

## Current preparation

- The GitHub repository was reachable and had no advertised refs on 16 November
  2026. No existing remote history was replaced.
- The package was rebuilt against local manuscript commit
  `179563403e3d85a3b14b4a5bf0fca3b42c346083`, with a clean manuscript tree.
  This records the local snapshot; the Overleaf remote was not fetched.
- Six recipes cover ten of the 32 current displays. The other 22 remain explicit
  coverage gaps; some are native method tables requiring a definitions audit.
- Historical figure dependencies are retained in the research archive. The
  current 500-Hz gap figure is checked against the manuscript; the older combined
  layout and the 534-Hz layout are supporting outputs.
- Private workspace prefixes were removed in a documented derived metadata
  export. See `METADATA.md` and `PUBLIC_EXPORT.json`.
- A CPU CI workflow checks integrity, unit tests and all six recipes after push.
  A configured workflow is not evidence of a completed GitHub Actions run.
- All six recipes passed locally in an isolated read-only container and a fresh
  CPU-only Python environment. Fifteen repository tests, 28 existing packaging
  tests and five metadata-export tests passed. See `ENVIRONMENT.md` for versions.

## Remaining release decisions

1. Approve the original-code license and redistribution terms for results and
   figures, including relevant coauthor permissions.
2. Confirm software citation authorship and the citation for the manuscript.
3. Complete or explicitly defer the remaining displays and checkpoint interfaces
   before describing this repository as full experimental reproduction.

## Saved-result reproduction

- Inspect `COVERAGE.md`: packaged recipes cover selected manuscript displays.
  The remainder must be added or explicitly declared outside the first release.
- Check the isolated run receipt against this exact `MANIFEST.json`.
- Keep the 534-Hz technical-record layout and the historical four-panel plot
  distinguished from the current 500-Hz manuscript figure in coverage reports.
- Preserve scientific checks and report failures without substituting newer
  results for the archived populations.
- Obtain an independent run by a colleague without the original workspace.

## Fresh evaluation and training

- Select the public generator revision by comparing required signal/SFT semantics.
  Do not pin the latest toolkit commit without checking compatibility.
- Package detector definitions, selected checkpoints and selection metadata,
  normalization/window conventions and complete search readout.
- Give calibration and held-out evaluation their own populations and commands.
- Provide a small bounded CPU/GPU example before exposing production-sized jobs.
- Release complete training configurations and statistical acceptance criteria;
  bit-identical weights across hardware are not an appropriate promise.

These interfaces are not implemented by the plotting command. Large checkpoints
belong in a reviewed, versioned artifact archive with checksummed downloads.

## Privacy, rights and citation

- Review `release_audit.json` and the derived metadata record. The scan reports
  filenames and counts, not matched values. It is a bounded warning scan, not
  comprehensive privacy clearance.
- Preserve the private immutable originals. If public metadata must be redacted,
  make a documented derived export and regenerate its integrity manifest.
  Never silently alter an archived receipt and claim its original hash.
- Confirm licenses for paper-specific code, result files and dependencies before
  adding a top-level license. The toolkit's license does not automatically settle
  rights for this separate collection. No third-party source is imported here
  by the consolidation tool.
- Confirm software authors and version before creating final
  `CITATION.cff` metadata. Cite the manuscript by its actual publication/preprint
  record when available; do not invent a DOI or publication status.
- Review a distributable environment/container separately. No container download
  link is promised in this candidate.
- Obtain explicit approval before committing/pushing the reviewed release. Only
  then update the paper's public-availability statement.
