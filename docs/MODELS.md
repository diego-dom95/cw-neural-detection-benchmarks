# Input representation and detection scores

Each example contains H1 and L1 data with shape `2 × 3 × 224 × 512`:
detector, channel, time and frequency. The channels are normalized real and
imaginary SFT coefficients and validity; each SFT spans 1800 seconds. Primary
training uses a Tukey window with parameter 0.001 and normalization determined
by the simulated one-sided noise PSD.

A missing SFT retains its time slot with zero quadratures. The validity-channel
and attention-mask treatments are specified separately in the gap experiments,
because changing that representation can alter detection at fixed observed data.

## ResNet-50

H1 and L1 pass through independently weighted ResNet-50 branches. The global-
mean version averages the final feature maps over time and frequency, then
concatenates the detector features for a joint classification head.

The frequency-maximum version averages over time only. The same classification
head evaluates each retained frequency location, and the largest logit becomes
the complete-band score. Keeping frequency location until this final step
reduces dilution of a narrow-band response by the surrounding noise.

## ViT-BASE

ViT-BASE adapts the CW transformer of Joshi and Prix. Each ten-bin input is
divided into patches spanning two SFTs and four frequency bins. The token
projection produces 512 features, followed by four pre-normalized encoder
layers with 16 attention heads and 512→256→512 feedforward blocks.
Mean-pooled features pass through a 64-unit hidden layer and a scalar head.
The complete-band score is the maximum across 503 overlapping input windows.

## Reference statistics and calibration

The ten-bin power statistic sums normalized power across detectors, time and
each frequency window, then takes the maximum across the same 503 windows.
Coherent references additionally use a phase model: supplied-parameter filtering
evaluates one specified template, and blind WEAVE maximizes over its bank.

Every detection threshold is calibrated on the complete search statistic.
This accounts for noise maxima introduced by frequency scanning or template
trials. See [scientific conventions](SCIENCE.md) for the calibration populations
and uncertainty definitions.

The current release analyzes saved outputs. Runnable architecture definitions,
weights and fresh-injection examples are listed among the remaining
[release work](RELEASE.md).
