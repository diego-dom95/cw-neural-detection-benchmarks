# Recovery under observed schedules

From the repository root:

```bash
python reproduce.py run observed_gaps --output /tmp/cw-observed-gaps
```

This study applies O3 observing schedules to simulated Gaussian backgrounds.
The 500- and 534-Hz comparisons measure recovery at fixed signal depth after
independent noise calibration for each condition.

The recipe recalculates 24 thresholds and held-out false-alarm fractions and
96 recovery points from saved scores, retaining the paired uncertainty
intervals from the original analysis. Outputs include a 96-row CSV, the
false-alarm table, separate carrier figures and a combined four-panel figure.

Table values and PNG pixels are checked against the reference outputs.
These plots are supporting evidence for the paper's gap analysis; their noise
backgrounds remain Gaussian.
