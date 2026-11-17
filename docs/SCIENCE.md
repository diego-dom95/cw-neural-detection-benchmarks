# Scientific conventions and scope

The main comparison uses 224 consecutive 1800-second SFTs in H1 and L1,
covering 4.667 days and 512 Fourier bins near 500 Hz. The primary neural
comparison uses a Tukey window with parameter 0.001. The blind coherent
comparison uses rectangular inputs with the corresponding neural evaluation.
These are separate populations and should not be merged into one calibration.

Sensitivity depth is `D = sqrt(S_h) / h0`, with the one-sided noise spectral
density convention defined in the paper. Larger depth means weaker strain.
The fixed-SNR study instead controls received network signal-to-noise ratio;
it answers a different question from a fixed-depth sky map.

A search returns one score for the complete input band. ViT and fixed ten-bin
power maximize over 503 overlapping ten-bin windows. Noise follows the same
decision rule as signals. Nominal 1% false alarms refer to this full search,
not to one pixel, one window, or an event rate per year. FAP denotes false-alarm
probability. Thresholds and test-noise populations are separate.

The primary sensitivity example uses 8192 calibration noise searches, another
8192 test noise searches and 2048 injections at each depth. Its plotted Wilson
intervals condition on the selected threshold. The phase/spin studies reuse
paired bootstrap draws that include calibration and test-sample variation.
Family summaries average individual-network results; they do not combine
network scores into an ensemble. Replotting draws does not rerun a bootstrap.

The coherent comparison keeps the supplied-parameter F statistic distinct from
the blind WEAVE bank maximum. Their parameter information and search trials
differ. WEAVE's finite noise sample limits tail calibration, so the curves
do not determine a precise equal-realized-FAP sensitivity ratio. The wrapper
recomputes the saved neural decisions and checks supplied-parameter decisions;
it reuses the audited WEAVE summary rather than running WEAVE again.

The phase intervention rotates signal components. Signal-only rotations
preserve injected signal power, but their interference with noise can change
the total pixel power. A measured response to phase is not itself a measurement
of coherent integration time. In the large-spin-down test, track width exceeds
the training range; full-band ResNet and ten-bin ViT/power windows have different
frequency coverage. The power comparator does not follow a candidate track.

The gap examples contain Gaussian simulations with O3-derived observing masks,
not calibrated searches of real strain. Fixed-SNR maps display 72 equal-area
sky cells with 200 sources per cell, without filling in unmeasured fine-scale
structure. The maps measure recovery averaged over the other sampled parameters.

Hash checks establish file integrity relative to the supplied manifest. They
are not signatures or independent verification of the physical model. The
manifest should be obtained from a trusted, reviewed release.
