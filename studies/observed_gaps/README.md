# Observed-gap sensitivity and false alarms

Local preparation only; do not upload before licensing and metadata review.

Run `python reproduce.py --output /absolute/path/to/a/new/directory`. Requires Python 3.10+, NumPy, Matplotlib and PyTorch. No GPU, LALSuite, checkpoints, original workspace or detector strain is needed. Use only trusted reviewed bundles; hashes establish integrity, not authenticity.

The unchanged archived exporter runs with input/output globals redirected into the bundle and output directory. Its manuscript-copy operation goes to an isolated `manuscript_export/` directory, never to the paper.

Checks recompute 24 calibration thresholds and held-out false-alarm fractions and 96 recovery points from saved scores. Archived paired intervals are retained, not recomputed. The native four-row false-alarm table must match byte for byte and the figure PNG must match pixel for pixel in the recorded environment. A 96-row CSV exposes the plotted values and intervals. PDF bytes may differ because of metadata.

This is Gaussian-noise sensitivity using O3 observing schedules. It does not establish calibrated real-detector-noise sensitivity or repeat the original waveform generation, GPU scoring, chunk audit or bootstrap calculations. Original plot files included under inputs are required to preserve the archived exporter's audit checks.

This candidate also reproduces the current 500-Hz main-text layout and the 534-Hz technical-record layout from the same verified 96-row CSV. Both PNGs must match the archived exports exactly.
