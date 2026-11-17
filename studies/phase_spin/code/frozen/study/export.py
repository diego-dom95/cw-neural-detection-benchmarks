"""Prepare compact journal figures from the verified, frozen analysis arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


FAMILIES = (
    (slice(0, 3), "ViT", "#2166ac", "o"),
    (slice(3, 6), "ResNet-50", "#b35806", "s"),
    (slice(6, 7), "Power", "#555555", "^"),
)
SPINDOWNS = np.array([0.0, -1e-10, -3e-10, -1e-9, -3e-9, -1e-8, -3e-8])


def load_analysis(directory):
    completion = json.loads((directory / "completion.json").read_text())
    for name in ("summary.json", "bootstrap.npz"):
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if actual != completion["hashes"][name]:
            raise ValueError(f"Changed analysis input: {name}")
    summary = json.loads((directory / "summary.json").read_text())
    with np.load(directory / "bootstrap.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not np.isfinite(arrays["d90"]).all():
        raise ValueError("A depth crossing is unresolved")
    return summary, arrays


def save_figure(figure, output, name):
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=220)
    plt.close(figure)


def phase_figure(summary, arrays, output):
    point = np.asarray(summary["point"])
    figure, axes = plt.subplots(
        2, 1, figsize=(3.4, 4.45), constrained_layout=True,
        gridspec_kw={"height_ratios": [1.15, 1]},
    )
    for selection, label, color, marker in FAMILIES:
        for condition, style in enumerate(("-", "--")):
            mean = point[selection, condition, 1:].mean(0)
            bounds = np.quantile(arrays["draws"][:, selection, condition, 1:].mean(1), [.025, .975], axis=0)
            axes[0].plot(
                summary["depths"], mean, linestyle=style, color=color,
                marker=marker if condition == 0 else None, markersize=3,
                label=label if condition == 0 else None,
            )
            axes[0].fill_between(summary["depths"], *bounds, color=color, alpha=.10, linewidth=0)
    axes[0].axhline(.9, color="0.6", linestyle=":", linewidth=.8)
    axes[0].set(xlabel=r"Sensitivity depth $D$ [Hz$^{-1/2}$]", ylabel=r"Detection probability $p_{\rm det}$", ylim=(.60, 1.01))
    axes[0].set_xticks(summary["depths"])
    axes[0].set_yticks([.6, .7, .8, .9, 1.])
    family_handles = [Line2D([], [], color=color, marker=marker, markersize=3, label=label)
                      for _, label, color, marker in FAMILIES]
    axes[0].legend(handles=family_handles, loc="lower left", fontsize=7, frameon=False, handlelength=1.5)
    axes[0].text(.97, .97, "(a)", transform=axes[0].transAxes, ha="right", va="top")
    names = ("per_sft_minus_intact", "per_sft_minus_global", "shifted_minus_aligned")
    for family, (selection, _, color, marker) in enumerate(FAMILIES):
        values = np.array([np.asarray(summary["phase_contrasts_d11"][name]["point"])[selection].mean() * 100 for name in names])
        bounds = np.array([np.quantile(arrays[name][:, selection].mean(1), [.025, .975]) * 100 for name in names])
        positions = np.arange(3) + (family - 1) * .19
        axes[1].vlines(positions, bounds[:, 0], bounds[:, 1], color=color, linewidth=1)
        axes[1].plot(positions, values, linestyle="none", color=color, marker=marker, markersize=4)
    axes[1].axhline(0, color="0.6", linestyle=":", linewidth=.8)
    axes[1].set_xticks(range(3), ["Per SFT\n− intact", "Per SFT\n− global", "Shifted\n− aligned"])
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].set(ylabel=r"Change in $p_{\rm det}$ [percentage points]", ylim=(-4.7, 1.1))
    axes[1].text(.03, .95, r"(b) $D=11$", transform=axes[1].transAxes, va="top")
    save_figure(figure, output, "signal_phase_sensitivity")


def spin_figure(summary, arrays, output):
    figure, axis = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    for selection, label, color, marker in FAMILIES:
        individual = np.array([[item["estimate"] for item in row] for row in summary["d90"][selection]])
        bounds = np.quantile(arrays["d90"][:, selection].mean(1), [.025, .975], axis=0)
        axis.fill_between(abs(SPINDOWNS), *bounds, color=color, alpha=.14, linewidth=0)
        if individual.shape[0] > 1:
            for values in individual:
                axis.plot(abs(SPINDOWNS), values, color=color, alpha=.35, linewidth=.55)
        axis.plot(abs(SPINDOWNS), individual.mean(0), color=color, marker=marker, markersize=3.5, label=label)
    axis.set_xscale("symlog", linthresh=1e-10)
    axis.set_xticks([0, 1e-10, 1e-9, 1e-8], ["0", r"$10^{-10}$", r"$10^{-9}$", r"$10^{-8}$"])
    axis.set_xlim(-1.5e-11, 4e-8)
    axis.set_ylim(6.65, 10.4)
    axis.axvspan(0, 1e-10, color="0.5", alpha=.12, linewidth=0)
    axis.text(.055, .06, "Training\nrange", transform=axis.transAxes, fontsize=7, color="0.3")
    axis.set(xlabel=r"Spin-down magnitude $|f_1|$ [Hz s$^{-1}$]", ylabel=r"Sensitivity depth $D_{90}$ [Hz$^{-1/2}$]")
    axis.legend(loc="lower left", bbox_to_anchor=(.36, .07), fontsize=7, frameon=False)
    save_figure(figure, output, "d90_spindown")


def numerical_summary(phase, phase_arrays, spin, spin_arrays):
    report = {"phase": {}, "spin": {}}
    for selection, label, _, _ in FAMILIES:
        phase_depths = np.array([[item["estimate"] for item in row] for row in phase["d90"][selection]])
        penalty = (phase_arrays["d90"][:, selection, 0] - phase_arrays["d90"][:, selection, 1]).mean(1)
        contrasts = {}
        for name in phase["phase_contrasts_d11"]:
            contrasts[name] = {
                "estimate_pp": float(np.asarray(phase["phase_contrasts_d11"][name]["point"])[selection].mean() * 100),
                "interval_pp": (np.quantile(phase_arrays[name][:, selection].mean(1), [.025, .975]) * 100).tolist(),
            }
        report["phase"][label] = {
            "mean_individual_d90": phase_depths.mean(0).tolist(),
            "mean_d90_penalty": float((phase_depths[:, 0] - phase_depths[:, 1]).mean()),
            "penalty_interval": np.quantile(penalty, [.025, .975]).tolist(),
            "contrasts": contrasts,
        }
        report["spin"][label] = np.array([[item["estimate"] for item in row] for row in spin["d90"][selection]]).mean(0).tolist()
    report["test_noise_fraction_by_model"] = np.asarray(phase["point"])[:, 0, 0].tolist()
    report["test_noise_intervals_by_model"] = np.asarray(phase["intervals"])[:, :, 0, 0].tolist()
    for label, reference in (("ResNet_minus_power", slice(6, 7)), ("ResNet_minus_ViT", slice(0, 3))):
        samples = spin_arrays["d90"][:, 3:6, -1].mean(1) - spin_arrays["d90"][:, reference, -1].mean(1)
        report[label] = np.quantile(samples, [.025, .975]).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "lines.linewidth": 1.2, "pdf.fonttype": 42})
    phase, phase_arrays = load_analysis(arguments.production / "phase/analysis")
    spin, spin_arrays = load_analysis(arguments.production / "spin/analysis")
    phase_figure(phase, phase_arrays, arguments.output)
    spin_figure(spin, spin_arrays, arguments.output)
    (arguments.output / "reported_numbers.json").write_text(
        json.dumps(numerical_summary(phase, phase_arrays, spin, spin_arrays), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
