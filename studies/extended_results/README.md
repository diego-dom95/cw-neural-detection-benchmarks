# Training, transfer and gap adaptation

From the repository root:

```bash
python reproduce.py run extended_results --output /tmp/cw-extended
```

The recipe reconstructs five figures: training-budget gains, independent-run
variation, carrier-frequency transfer, controlled-gap recovery and gap
adaptation with complete-data retention.

It also exports Tables II and III numerically, supplementary CNN curves,
retention contrasts and validation summaries. The single-network and
repeated-training populations in Table II have separate CSVs. Generator
summaries are reduced from recorded comparisons, and the 120 DemodGeneric
residuals are recalculated from saved score pairs.

Figure pixels are checked against reference PNGs; uncertainty intervals are
reused from saved analyses. `archive/` holds additional supporting plots for
inspection. Their scientific scope is described in the
[evidence guide](../../docs/EVIDENCE.md).
