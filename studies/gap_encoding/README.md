# Gap-encoding figure: local reproduction example

Run `python reproduce.py --output /absolute/path/to/a/new/directory`.
Requires Python 3.10+, NumPy and Matplotlib. No GPU, LALSuite, original workspace, checkpoint or detector data is required. The original plotting script is unchanged; the wrapper redirects only its input/output globals.

Checks: every packaged file hash, the original audit-summary linkage, 28 CSV rows byte for byte, and the PNG pixel array exactly. PDF bytes are not compared because creation metadata can differ. The report records the actual plotting environment. This does not replay the raw-score audit, bootstrap or inference. Run only trusted reviewed code; file hashes are integrity checks, not digital signatures.

Local preparation only. Licensing, historical path redaction and public artifact distribution are not yet reviewed. Do not upload this bundle.
