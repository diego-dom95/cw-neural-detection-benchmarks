# Validity-channel comparison

From the repository root:

```bash
python reproduce.py run gap_encoding --output /tmp/cw-gap-encoding
```

The independent confirmation compares representations of missing observations
at fixed network weights and observed SFT coefficients. It tests whether
holding validity constant changes recovery when the missing quadratures
remain zero.

The command reconstructs the figure and 28-row numerical table from saved
summaries, checking the CSV and PNG against their reference outputs. Reported
intervals come from the original analysis. The output record lists the checks
and plotting environment.

See [supporting evidence](../../docs/EVIDENCE.md) for the relation between
this confirmation and the preceding exploratory diagnostic.
