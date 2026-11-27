# Supporting results and validation

The records below supply numerical detail and controls for the main paper.
Executable analyses are identified by recipe name; linked plots labelled as
records can be inspected directly. The [figure index](COVERAGE.md) describes
the computation repeated by each recipe.

## Signal generation and coherent statistics

The [generation records](../studies/extended_results/inputs/validation/)
compare CPU/V100 simulations with LALSuite MakeFakedata at matched heterodyned
1-Hz sampling, epochs, ephemerides, source parameters and window conventions.
They include the deterministic epoch-phase translation and report the complex
residual before any empirical phase fit. A separate 32-source audit compares
the retained band with an 898-bin reference spectrum.

The [DemodGeneric comparison](../studies/extended_results/inputs/validation/demod.json)
evaluates the two implementations on identical SFTs. `extended_results`
recalculates all [120 residuals](../studies/extended_results/inputs/validation/demod_points.csv)
from the saved scores and checks them against the recorded table. The
[validation plot](../studies/extended_results/archive/fstat_validation.pdf)
shows their distribution. These finite comparisons establish agreement for
the tested geometry and numerical conventions; fresh LALSuite runs are a
separate validation step.

The [paired window results](../studies/extended_results/inputs/retention/window-transfer.json)
and [difference plot](../studies/extended_results/archive/window_transfer_difference.pdf)
support using rectangular neural inputs alongside the coherent references.
Their small point estimates should be interpreted with the quoted intervals,
which permit larger effects than the estimates themselves.

## Architecture and training

[Six-method summaries](../studies/sensitivity/inputs/) include ResNeXt-50 and
ConvNeXt-Tiny as supplementary global-mean-pooling comparisons. Each has one
training run. `extended_results` exports their sensitivity table and complete
depth curves alongside the principal networks.

[Paired primary contrasts](../studies/extended_results/inputs/contrasts/)
and the [three-run results](../studies/extended_results/inputs/training_repetitions.json)
retain their separate evaluation populations. Family means average independently
calibrated recovery fractions. Stored contrast directions are explicit: reversing
a difference also reverses the order and signs of its interval endpoints.

## Phase, frequency and source geometry

The [earlier phase test](../studies/extended_results/inputs/phase/whole_input.json)
rotates signal and noise together in blocks of 1, 8, 32 or 224 SFTs, with a
separate threshold for each condition. The final `phase_spin` analysis rotates
the injected signal at fixed noise and threshold. Its two-SFT block comparison
uses a cyclic one-SFT shift, so one block crosses the observation endpoints.
Patch-alignment dependence supports a local phase contribution; identifying
the network's internal computation would require further evidence.

[Carrier-transfer records](../studies/extended_results/inputs/transfer/)
provide the six-carrier metrics, sampled depth brackets and paired contrasts.
The networks remain fixed and each carrier has its own noise calibration.
`extended_results` verifies count-derived fractions before plotting the results.

[Fixed-depth orientation profiles](../studies/extended_results/inputs/selection/profiles.csv)
and their [plot](../studies/extended_results/archive/source_orientation_selection_column.pdf)
include the effect of inclination and antenna response on received amplitude.
The paper quotes complete-data 500-Hz, depth-11 rows. The separate `fixed_snr`
analysis holds received network SNR constant to examine residual selection.

## Observing gaps and adaptation

[Controlled-gap summaries](../studies/extended_results/inputs/gaps/) and the
[full metrics table](../studies/extended_results/inputs/transfer/metrics.csv)
underlie the reconstructed gap curves. Each mask retains half the time slots,
and its threshold is calibrated separately. The losses include both reduced
exposure and changes in the model's response to the input. The supporting
[score-distribution plot](../studies/extended_results/archive/frozen_gap_score_distributions.pdf)
is available as a saved record.

`observed_gaps` recomputes the supporting 500/534-Hz recovery curves and
noise-alarm table from saved scores. All backgrounds are simulated Gaussian
noise with O3-derived observing schedules.

[Continuation-training records](../studies/extended_results/inputs/retention/)
compare complete-data continuation, gap augmentation and augmentation with
empty-token masking across three initializations. `extended_results` redraws
the recovery figure and exports the retention contrasts; a
[compact contrast plot](../studies/extended_results/archive/retention_contrasts_column.pdf)
is also available. `gap_encoding` reproduces the independent constant-validity
confirmation. Its result concerns the particular trained encoding and should
be distinguished from the preceding exploratory diagnostic.

## Attribution and computational cost

The [loud](../studies/extended_results/archive/attribution_loud_compact.pdf) and
[weak](../studies/extended_results/archive/attribution_weak_compact.pdf)
integrated-gradient maps accompany [mask metrics](../studies/extended_results/inputs/attribution/mask_metrics.csv).
With an identical-noise baseline, the attribution is weighted by the added
signal. Substantial track alignment survives fusion-head randomization, so
visual alignment alone cannot establish learned tracking. These are supporting
records; the current recipes do not recompute the attribution maps.

The [timing data](../studies/extended_results/inputs/cost/timings.csv) give
warmed GPU-resident batch-one measurements for the neural, power and
single-template statistics. WEAVE includes the operational full bank and SFT
I/O with a precomputed metric setup. `extended_results` combines these with
training costs for Table III. The measurements compare computational costs
at different search sensitivities and supplied parameter information.

Remaining evidence and execution interfaces are listed in
[available functionality](RELEASE.md).
