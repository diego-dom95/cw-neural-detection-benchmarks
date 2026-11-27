# Scientific conventions

## Observing geometry and signal strength

The benchmark uses 224 consecutive 1800-second SFTs from H1 and L1,
covering 4.667 days and 512 frequency bins near 500 Hz. The primary neural
comparison uses a Tukey window with parameter 0.001. The coherent comparison
evaluates both the coherent statistics and neural networks on rectangular
inputs, with separate calibration and test populations.

Sensitivity depth is `D = sqrt(S_h) / h0`, where `S_h` is the one-sided
noise PSD and `h0` is the intrinsic signal amplitude. Increasing depth
therefore weakens the signal at fixed noise. At a given depth, inclination
and detector antenna response still affect the received SNR. The fixed-SNR
study removes this amplitude variation to examine residual dependence on
signal geometry.

## Search statistic and calibration

One search returns one score for the complete input band. ViT-BASE and the
ten-bin power statistic take a maximum across 503 overlapping windows. Applying
the same maximization to noise accounts for those search trials when calibrating
the threshold. The nominal 1% false-alarm probability (FAP) is per complete-band
search; it is distinct from an event rate per unit time.

The primary evaluation uses 8192 calibration-noise searches, 8192 independent
test-noise searches and 2048 injections at each depth. Its Wilson intervals
condition on the calibrated threshold. Paired bootstrap analyses also include
calibration and finite-test variation, with pairing preserved across the
relevant models and conditions. Variation across three training runs is reported
separately: family means average the detection probabilities of independently
calibrated networks.

## Coherent references

Supplied-parameter filtering evaluates the phase history specified by the
injection. Blind WEAVE searches a fixed bank and returns its maximum statistic,
incurring both template mismatch and a larger noise-trials threshold. These
differences in supplied information govern the interpretation of their
sensitivity curves. WEAVE's finite noise sample further limits the precision
of an equal-realized-FAP sensitivity ratio.

The companion recalculates saved neural decisions, checks supplied-parameter
recovery and plots the recorded WEAVE results. The computation performed by
each recipe is listed in the [figure index](COVERAGE.md).

## Phase and frequency evolution

The signal-only phase intervention preserves injected signal power and
simultaneous inter-detector signal phase. Its interference with fixed noise can
still change total pixel power. The resulting recovery change measures dependence
on the altered phase relations; assigning a coherent integration time would
require an additional test.

Larger spin-down broadens tracks beyond the training range. Full-band ResNet
and the ten-bin ViT windows then have different frequency coverage. The power
reference also integrates within stationary ten-bin windows, so its loss on a
drifting track must be interpreted alongside that limited coverage.

## Source selection and observing gaps

Fixed-SNR maps use 72 equal-area sky cells with 200 sources per cell. Each cell
reports recovery averaged over the other sampled source parameters at the
measured resolution.

The observing-gap studies apply controlled masks or O3-derived schedules to
Gaussian simulations. They separate changes in physical exposure from changes
in the trained response to missing-data encoding. Their calibration and recovery
measurements apply to these simulated backgrounds; real detector strain requires
a separate assessment of non-Gaussian noise and instrumental artifacts.
