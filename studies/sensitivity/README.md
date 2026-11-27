# Sensitivity and frequency readout

From the repository root:

```bash
python reproduce.py run sensitivity --output /tmp/cw-sensitivity
```

The recipe compares global-mean ResNet-50, frequency-max ResNet-50, ViT-BASE
and ten-bin accumulated power. It checks all six saved method summaries against
the 102-row numerical table, then exports the four principal methods as 68 rows
and reproduces their sensitivity figure.

Outputs include `sensitivity.csv`, the original four-row results table and
PDF/PNG figures. The intervals are the saved conditional Wilson intervals.
The [complete Table II](../../docs/COVERAGE.md) also includes the independent
training comparison, exported by `extended_results`.

This command uses saved numerical summaries. The output record contains the
table and image checks and software versions.
