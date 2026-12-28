"""Train a classifier and compare its recovery with a power sum on simulated data."""
import argparse
import json
from pathlib import Path

import torch

from cwbench import BandPower, DualDetectorCNN, FullBandViT, TrackPower, evaluate, fit
from cwbench.benchmark import Benchmark
from cwbench.data import GaussianStream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the checkpoint and results")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", choices=("resnet", "resnet-mean", "vit"), default="resnet")
    parser.add_argument("--full-band", action="store_true", help="use the 224 by 512 paper geometry")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--track-sky", type=int, help="also evaluate track power with this many directions")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2 or args.batch_size % 2:
        parser.error("use positive steps and a positive even batch size")
    if args.track_sky is not None and args.track_sky < 1:
        parser.error("--track-sky must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(4701)
    benchmark = Benchmark() if args.full_band else Benchmark(time_bins=16, frequency_bins=320)
    stream = GaussianStream(benchmark, device=args.device, seed=4701)
    if args.model == "vit":
        model = FullBandViT(time_bins=benchmark.time_bins)
    else:
        model = DualDetectorCNN(readout="global_mean" if args.model == "resnet-mean" else "frequency_max")
    model.to(args.device)
    print("This example uses eight noise observations for calibration, too few to estimate sensitivity.", flush=True)
    training = fit(model, stream, steps=args.steps, batch_size=args.batch_size, validation_interval=4,
                   validation_seed=681001, calibration_count=8, noise_count=4,
                   signal_count=2, evaluation_batch_size=2, checkpoint=args.output/"selected.pt")
    results = {}
    statistics = {args.model: model, "power": BandPower()}
    if args.track_sky:
        statistics["track"] = TrackPower.from_stream(stream, sky_points=args.track_sky)
    for name, statistic in statistics.items():
        results[name], scores = evaluate(statistic, stream, [5., 11.], calibration_count=8,
                                         noise_count=4, signal_count=2, batch_size=2, seed=781001)
        torch.save(scores, args.output/f"{name}_scores.pt")
    record = {"scope": "pipeline check only", "model": args.model, "benchmark": benchmark.manifest(),
              "steps": args.steps, "batch_size": args.batch_size, "track_sky": args.track_sky,
              "training": training, "evaluation": results}
    (args.output/"results.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("Saved the selected weights, test scores and results in", args.output)


if __name__ == "__main__":
    main()
