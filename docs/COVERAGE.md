# Figure and table index

Run a recipe with `python reproduce.py run NAME --output /tmp/new-results`.
The numbering below follows the 27 November 2026 manuscript. The seven
recipes regenerate its twelve figures and export Tables II and III as CSV
files. For a new comparison of track power and WEAVE with gaps, see the
[WEAVE example](WEAVE.md).

| Paper item | Content | Recipe |
|---|---|---|
| Figure 1 | Training-budget gains | `extended_results` |
| Figure 2 | Architecture and frequency-readout sensitivity | `sensitivity` |
| Figure 3 | Independent-training variability | `extended_results` |
| Figure 4 | Blind coherent and supplied-parameter comparisons | `coherent_reference` |
| Figure 5 | Signal-phase controls | `phase_spin` |
| Figure 6 | Carrier-frequency transfer | `extended_results` |
| Figure 7 | Sensitivity versus spin-down | `phase_spin` |
| Figure 8 | Source selection at fixed network SNR | `fixed_snr` |
| Figure 9 | Controlled observing gaps | `extended_results` |
| Figure 10 | Gap adaptation and complete-data retention | `extended_results` |
| Figure 11 | Validity-channel encoding | `gap_encoding` |
| Figure 12 | Fixed-SNR sky-efficiency maps | `fixed_snr` |
| Table I | Benchmark configuration | Code-checked export pending |
| Table II | Primary and repeated-training results | `extended_results` |
| Table III | Training and inference costs | `extended_results` |

## Analysis performed by each recipe

| Recipe | Computation repeated |
|---|---|
| `sensitivity` | Checks archived counts and fractions; redraws the curves and original single-run table. |
| `extended_results` | Redraws training/transfer/gap summaries; exports numerical tables; checks saved generator metrics and DemodGeneric residuals. |
| `coherent_reference` | Recalculates neural thresholds and recovery from scores, checks supplied-parameter recovery, and plots the archived WEAVE summary. |
| `phase_spin` | Reduces saved bootstrap draws and redraws phase/spin-down results. |
| `fixed_snr` | Checks numerical summaries and redraws profiles and sky maps. |
| `gap_encoding` | Reconstructs the confirmation figure and table from saved summaries. |
| `observed_gaps` | Recalculates thresholds and recovery from scores; exports the supporting 500/534-Hz curves and false-alarm table. |

Table II's single-network and repeated-training results use separate populations
and are exported in separate CSVs. Figure numbers follow the manuscript version
identified in `COVERAGE.json`. Additional controls are indexed in
[supporting evidence](EVIDENCE.md).
