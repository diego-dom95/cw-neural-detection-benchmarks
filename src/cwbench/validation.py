from __future__ import annotations

import math

import torch

from .evaluation import calibrate_threshold, count_exceedances


def wilson_interval(successes: int, count: int) -> list[float]:
    if type(count) is not int or type(successes) is not int or count <= 0 or not 0 <= successes <= count:
        raise ValueError("require integer 0 <= successes <= positive count")
    quantile = 1.959963984540054
    proportion = successes / count
    denominator = 1 + quantile**2 / count
    center = (proportion + quantile**2 / (2 * count)) / denominator
    radius = quantile * math.sqrt(proportion * (1 - proportion) / count +
                                  quantile**2 / (4 * count**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize_scores(scores: torch.Tensor, threshold: float) -> dict:
    result = count_exceedances(scores, threshold)
    result["wilson_95_conditional_on_threshold"] = wilson_interval(result["exceedances"], result["count"])
    return result


@torch.no_grad()
def evaluate(model, stream, depths: list[float], *, calibration_count: int,
             noise_count: int, signal_count: int, batch_size: int, seed: int,
             progress=None) -> tuple[dict, dict]:
    if any(type(value) is not int or value <= 0 for value in
           (calibration_count, noise_count, signal_count, batch_size)):
        raise ValueError("counts and batch size must be positive integers")
    if not depths or any(not math.isfinite(depth) or depth <= 0 for depth in depths):
        raise ValueError("depths must be positive and finite")
    if len(set(depths)) != len(depths):
        raise ValueError("depths must be unique")
    if stream.generator.initial_seed() in range(seed, seed + 3):
        raise ValueError("use evaluation seeds separate from the training stream")
    modes = [(module, module.training) for module in model.modules()]
    generator_state = stream.generator.get_state()
    model.eval()

    def collect(count: int, collection_seed: int, depth: float | None = None):
        stream.generator.manual_seed(collection_seed)
        chunks = []
        for start in range(0, count, batch_size):
            size = min(batch_size, count - start)
            inputs = stream.noise_batch(size) if depth is None else stream.signal_batch(size, depth)
            logits = model(inputs)
            if logits.shape != (size,) or not torch.isfinite(logits).all():
                raise RuntimeError("evaluation requires one finite logit per search")
            chunks.append(logits.detach().cpu())
            if progress is not None and (start == 0 or (start + size) % 256 == 0 or start + size == count):
                progress({"collection_seed": collection_seed, "depth": depth,
                          "completed": start + size, "count": count})
        return torch.cat(chunks)

    try:
        calibration = collect(calibration_count, seed)
        threshold = calibrate_threshold(calibration, stream.benchmark.false_alarm_probability)
        noise = collect(noise_count, seed + 1)
        signal_scores = {str(depth): collect(signal_count, seed + 2, depth) for depth in depths}
        result = {
            "seed": seed, "batch_size": batch_size,
            "calibration_count": calibration_count, "threshold": threshold,
            "target_false_alarm_probability": stream.benchmark.false_alarm_probability,
            "noise": summarize_scores(noise, threshold),
            "signals": {depth: summarize_scores(values, threshold)
                        for depth, values in signal_scores.items()},
            "interval_scope": "95% Wilson binomial intervals conditional on the calibrated threshold",
            "sampling": "separate calibration/noise/signal seeds; signals paired across depths at fixed batch size",
        }
        return result, {"calibration": calibration, "noise": noise, "signals": signal_scores}
    finally:
        stream.generator.set_state(generator_state)
        for module, mode in modes:
            module.training = mode
