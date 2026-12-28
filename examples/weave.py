"""Search one simulated H1/L1 band with the LALSuite WEAVE executables."""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shlex
import subprocess

import torch

from cwbench import pack_inputs


PATCHES = 1024
GUARD = 128


def observing_mask(schedule):
    if schedule == "complete":
        return torch.ones(2, 224, dtype=torch.bool)
    manifest = Path(__file__).resolve().parents[1] / "studies/gap_encoding/inputs/manifest.json"
    geometry = json.loads(manifest.read_text())["geometries"][0]
    mask = torch.tensor(geometry["mask"], dtype=torch.bool)
    if (geometry["name"] != "window-20-crop-00/500Hz" or mask.shape != (2, 224)
            or mask.sum(1).tolist() != [145, 145] or not torch.equal(mask[0], mask[1])):
        raise ValueError("unexpected observing schedule")
    return mask


def write_sfts(folder, benchmark, normalized, valid):
    """Undo whitening and the reference-epoch heterodyne before writing observed SFTs."""
    import lal
    import lalpulsar

    if benchmark.sft_window != "rectangular" or normalized.shape != (2, benchmark.time_bins, benchmark.frequency_bins):
        raise ValueError("expected rectangular two-detector SFTs matching the export geometry")
    offsets = torch.arange(benchmark.time_bins, dtype=torch.float64) * benchmark.tsft
    phase = 2 * math.pi * benchmark.heterodyne_frequency * (benchmark.duration / 2 - offsets)
    physical = normalized.to(torch.complex128) * (benchmark.sqrt_sx * math.sqrt(benchmark.tsft / 2))
    physical = physical / torch.exp(1j * phase)[None, :, None]
    first = benchmark.manifest()["first_bin_center_hz"]
    for detector, name in enumerate(("H1", "L1")):
        slots = valid[detector].nonzero().flatten().tolist()
        vector = lalpulsar.CreateSFTVector(len(slots), benchmark.frequency_bins)
        for index, slot in enumerate(slots):
            sft = vector.data[index]
            sft.name = name
            sft.epoch = lal.LIGOTimeGPS(benchmark.start_time + slot * benchmark.tsft)
            sft.f0 = first
            sft.deltaF = 1 / benchmark.tsft
            sft.data.data[:] = physical[detector, slot].to(torch.complex64).numpy()
        lalpulsar.WriteSFTVector2NamedFile(vector, str(folder / f"{name}.sft"),
                                          "rectangular", 0., "Gaussian simulation")
    pattern = str(folder / "*.sft")
    catalog = lalpulsar.SFTdataFind(pattern, lalpulsar.SFTConstraints())
    if catalog.length != int(valid.sum()):
        raise RuntimeError("exported SFT count differs from observing schedule")
    return pattern


def prepare(folder, benchmark, seed, depth, schedule):
    from cwbench.data import GaussianStream

    stream = GaussianStream(benchmark, seed=seed)
    simulator = stream.simulator
    export = replace(benchmark, frequency_bins=benchmark.frequency_bins + 2 * GUARD)
    shape = (2, export.time_bins, export.frequency_bins)
    values = simulator.generate_whitened_noise(shape, generator=stream.generator)
    if depth is not None:
        parameters = simulator.sample_parameters(1, depth=depth, generator=stream.generator)
        signal, _ = simulator.generate_signal_sfts(parameters, whiten=True,
                                                    number_frequency_bins=export.frequency_bins)
        values += signal[0].to(values.dtype)
    valid = observing_mask(schedule)
    inputs = pack_inputs(values[None, ..., GUARD:-GUARD], valid[None])
    torch.save(inputs, folder / "inputs.pt")
    return write_sfts(folder, export, values, valid), simulator.physics.ephemeris_directory


def setup_command(benchmark, segments, ephemerides):
    return [
        "lalpulsar_WeaveSetup", "--output-file=setup.fits", "--detectors=H1,L1",
        "--metric-type=all-sky", "--spindowns=1",
        f"--first-segment={benchmark.start_time}/{benchmark.duration / segments}",
        f"--segment-count={segments}", f"--ref-time={benchmark.start_time + benchmark.duration / 2}",
        f"--ephem-earth={ephemerides / 'earth00-40-DE405.dat.gz'}",
        f"--ephem-sun={ephemerides / 'sun00-40-DE405.dat.gz'}",
    ]


def search_command(pattern, benchmark, segments, mismatch, patch, method):
    command = [
        "lalpulsar_Weave", "--setup-file=setup.fits", f"--output-file=patch-{patch}.fits",
        f"--sft-files={pattern}", f"--sky-patch-count={PATCHES}", f"--sky-patch-index={patch}",
        f"--freq={benchmark.reference_frequency},{benchmark.reference_frequency + benchmark.source_bandwidth}",
        f"--f1dot={benchmark.minimum_spindown},{benchmark.maximum_spindown}",
        f"--semi-max-mismatch={mismatch}", f"--interpolation={'TRUE' if segments > 1 else 'FALSE'}",
        f"--Fstat-method={method}", f"--Fstat-assume-sqrtSX={benchmark.sqrt_sx},{benchmark.sqrt_sx}",
        "--Fstat-Dterms=8", "--toplist-limit=1", "--extra-statistics=coh2F",
    ]
    if segments > 1:
        command.append(f"--coh-max-mismatch={mismatch}")
    return command


def read_candidate(path, segments):
    from astropy.io import fits

    with fits.open(path) as document:
        rows = document["mean2F_toplist"].data
        if len(rows) != 1:
            raise ValueError("expected one loudest candidate")
        score = float(rows["mean2F"][0])
        values = rows["coh2F"].reshape(-1).astype(float).tolist()
        if (len(values) != segments or not math.isfinite(score) or
                not math.isclose(sum(values) / segments, score, rel_tol=2e-6, abs_tol=2e-5)):
            raise ValueError("inconsistent segment statistics")
        return {"mean2F": score, "coh2F": values,
                **{name: float(rows[name][0]) for name in ("alpha", "delta", "freq", "f1dot")}}


def run(command, folder, log):
    with (folder / log).open("x") as handle:
        print(shlex.join(command), file=handle, flush=True)
        subprocess.run(command, cwd=folder, check=True, timeout=300, stdout=handle,
                       stderr=subprocess.STDOUT, env={**os.environ, "LAL_FSTAT_FFT_PLAN_MODE": "ESTIMATE"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--schedule", choices=("complete", "gapped"), default="complete")
    parser.add_argument("--segments", type=int, choices=(1, 4), default=1)
    parser.add_argument("--method", choices=("ResampGeneric", "ResampCUDA"), default="ResampGeneric")
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument("--depth", type=float, help="omit for noise alone")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--patch", type=int, default=0, help="single diagnostic sky patch (0 to 1023)")
    scope.add_argument("--all-sky", action="store_true", help="expensive: run all 1024 patches")
    scope.add_argument("--prepare-only", action="store_true", help="write SFTs and setup without searching")
    args = parser.parse_args()
    if not 0 <= args.patch < PATCHES:
        parser.error("sky patch out of range")
    if args.depth is not None and (not math.isfinite(args.depth) or args.depth <= 0):
        parser.error("depth must be positive and finite")
    from cwbench.benchmark import Benchmark

    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    benchmark = Benchmark(sft_window="rectangular", sft_window_parameter=0.)
    mismatch = 0.1 if args.schedule == "complete" and args.segments == 1 else 0.2
    settings = {**vars(args), "output": str(folder), "benchmark": benchmark.manifest(),
                "mismatch": mismatch, "sky_patches": PATCHES, "guard_bins_per_side": GUARD}
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    pattern, ephemerides = prepare(folder, benchmark, args.seed, args.depth, args.schedule)
    run(setup_command(benchmark, args.segments, ephemerides.resolve()), folder, "setup.log")
    if args.prepare_only:
        return
    patches = range(PATCHES) if args.all_sky else [args.patch]
    candidates = []
    for patch in patches:
        command = search_command(pattern, benchmark, args.segments, mismatch, patch, args.method)
        run(command, folder, f"patch-{patch}.log")
        candidate = read_candidate(folder / f"patch-{patch}.fits", args.segments)
        candidates.append({"patch": patch, **candidate})
    winner = max(candidates, key=lambda candidate: candidate["mean2F"])
    result = {"scope": "all sky" if args.all_sky else "one patch only",
              "completed_patches": len(candidates), "winner": winner}
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
