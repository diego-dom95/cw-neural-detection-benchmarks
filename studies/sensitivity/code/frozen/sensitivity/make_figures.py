from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "DL_detectors/runs"
PHASE6 = RUNS / "phase6_vit_1m_seed4701_retry20260916"
FIGURES = HERE / "figures"
SOURCES = {}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#333333"]


def record(path):
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(path):
    return json.loads(record(path).read_text())


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(figure)


def architecture_comparison(included_labels=None, figure_name="sensitivity", table_name="results_table.tex"):
    source = record(PHASE6 / "all_models_comparison/metrics.csv")
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    configurations = [
        ("ResNet-50 / global mean", "ResNet-50, mean", "residual_comparison/model_1_resnet50.json"),
        ("ResNet-50 / frequency max", "ResNet-50, frequency max", "comparison/model_2_resnet50.json"),
        ("ResNeXt-50 / global mean", "ResNeXt-50", "residual_comparison/model_2_resnext50_32x4d.json"),
        ("ConvNeXt-Tiny / global mean", "ConvNeXt-Tiny", "convnext_comparison/model_1_convnext_tiny.json"),
        ("ViT-BASE adapter / full-band maximum", "ViT-BASE", "comparison/model_1_vit_base.json"),
        ("Fixed 10-bin band power", "10-bin power", "power/final.json"),
    ]
    assert set(row["model"] for row in rows) == {entry[0] for entry in configurations}
    if included_labels is not None and not set(included_labels) <= {entry[1] for entry in configurations}:
        raise ValueError("unknown configuration requested")
    figure, axes = plt.subplots(1, 2, figsize=(7.05, 2.8), gridspec_kw={"width_ratios": [1.45, 1]})
    table = []
    for (label, legend, result_path), color in zip(configurations, COLORS):
        data = read_json(PHASE6 / result_path)
        assert data["seed"] == 885001 and data["batch_size"] == 8
        assert data["calibration_count"] == 8192 and data["target_false_alarm_probability"] == .01
        model_rows = [row for row in rows if row["model"] == label]
        assert len(model_rows) == 17
        assert {row["depth_or_noise"] for row in model_rows} == {"noise", *data["signals"]}
        for row in model_rows:
            is_noise = row["depth_or_noise"] == "noise"
            result = data["noise"] if is_noise else data["signals"][row["depth_or_noise"]]
            assert int(row["count"]) == result["count"] == (8192 if is_noise else 2048)
            assert int(row["detections"]) == result["exceedances"]
            assert float(row["fraction"]) == result["fraction"] == result["exceedances"] / result["count"]
            assert [float(row["wilson_low"]), float(row["wilson_high"])] == result["wilson_95_conditional_on_threshold"]
        if included_labels is not None and legend not in included_labels:
            continue
        signals = sorted((row for row in model_rows if row["depth_or_noise"] != "noise"),
                         key=lambda row: float(row["depth_or_noise"]))
        noise = next(row for row in rows if row["model"] == label and row["depth_or_noise"] == "noise")
        depths = np.array([float(row["depth_or_noise"]) for row in signals])
        fractions = np.array([float(row["fraction"]) for row in signals])
        low = np.array([float(row["wilson_low"]) for row in signals])
        high = np.array([float(row["wilson_high"]) for row in signals])
        for axis in axes:
            axis.plot(depths, fractions, ".-", color=color, label=legend, lw=1.1, ms=3)
            axis.fill_between(depths, low, high, color=color, alpha=.10, linewidth=0)
        passing = np.flatnonzero(fractions >= .9)
        crossing = passing[-1]
        bracket = f"{depths[crossing]:g}--{depths[crossing + 1]:g}"
        values = [float(next(row["fraction"] for row in signals if float(row["depth_or_noise"]) == depth)) for depth in (8, 11, 15)]
        table.append(f"{legend} & {100 * float(noise['fraction']):.2f} & " + " & ".join(f"{value:.3f}" for value in values) + f" & {bracket} \\")
    for axis in axes:
        axis.axhline(.9, color=".5", ls=":", lw=.8)
        axis.set_xlabel(r"Sensitivity depth $D$ [Hz$^{-1/2}$]")
        axis.grid(alpha=.18)
    axes[0].set(xlim=(3, 40), ylim=(0, 1.03), ylabel=r"Detection probability $p_{\rm det}$")
    axes[1].set(xlim=(6.5, 11), ylim=(.65, 1.005), title="90% crossing region")
    axes[0].legend(fontsize=6.5, loc="upper right", frameon=True,
                   facecolor="white", edgecolor="none", framealpha=1)
    figure.tight_layout(pad=.5)
    save(figure, figure_name)
    (HERE / table_name).write_text("\n".join(row + chr(92) for row in table) + "\n")


def budget_comparison():
    figure, axes = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
    cases = [("phase4c_mixture_400k_seed4701", "100,000 → 400,000 examples"),
             ("phase4d_mixture_1m_seed4701", "400,000 → 1,000,000 examples")]
    for axis, (run, title) in zip(axes, cases):
        for index, (readout, label) in enumerate((("global_mean", "Global mean"), ("frequency_max", "Frequency max")), 1):
            data = read_json(RUNS / run / f"budget_comparison/model_{index}_{readout}/comparison.json")["bootstrap"]
            depths = np.asarray(data["depths"], dtype=float)
            indices = [data["metrics"].index(depth) for depth in data["depths"]]
            delta = np.asarray(data["delta"])[indices]
            interval = np.asarray(data["delta_nested_95"])[indices]
            axis.plot(depths, delta, ".-", color=COLORS[index - 1], label=label, ms=3)
            axis.fill_between(depths, interval[:, 0], interval[:, 1], color=COLORS[index - 1], alpha=.15)
        axis.axhline(0, color=".5", lw=.7)
        axis.set(title=title, ylabel=r"$\Delta p_{\rm det}$", xlim=(3, 20))
        axis.grid(alpha=.18)
    axes[0].legend(fontsize=7, frameon=False)
    axes[-1].set_xlabel(r"Sensitivity depth $D$ [Hz$^{-1/2}$]")
    figure.tight_layout(pad=.5)
    save(figure, "budget")


def amplitude_response():
    figure, axes = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True, sharey=True)
    for axis, run, title in zip(axes, ("phase4_readout_seed4701", "phase4b_mixture_seed4701"),
                                ("Training at D = 8", "Training cycle: D = 3, 5, 8, 11")):
        for index, label in enumerate(("Global mean", "Frequency max"), 1):
            data = read_json(RUNS / run / f"comparison/model_{index}_resnet50.json")
            depths = sorted(float(depth) for depth in data["signals"] if float(depth) <= 15)
            strength = np.array([8 / depth for depth in depths])
            order = np.argsort(strength)
            fractions = np.array([data["signals"][str(depth)]["fraction"] for depth in depths])
            intervals = np.array([data["signals"][str(depth)]["wilson_95_conditional_on_threshold"] for depth in depths])
            axis.plot(strength[order], fractions[order], ".-", label=label, color=COLORS[index - 1], ms=3)
            axis.fill_between(strength[order], intervals[order, 0], intervals[order, 1], color=COLORS[index - 1], alpha=.12)
        axis.set(title=title, ylim=(0, 1.04), ylabel=r"$p_{\rm det}$")
        axis.axvline(1, color=".5", ls=":", lw=.8)
        axis.grid(alpha=.18)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    axes[-1].set_xlabel(r"Signal amplitude relative to $D=8$: $8/D$")
    figure.tight_layout(pad=.5)
    save(figure, "amplitude")


def cost_table():
    rows = []
    configurations = [
        ("ResNet-50, mean", 47540609, "phase4d_mixture_1m_seed4701/global_mean"),
        ("ResNet-50, frequency max", 47540609, "phase4d_mixture_1m_seed4701/frequency_max"),
        ("ResNeXt-50", 46484353, "phase5_architectures_1m_seed4701/resnext50"),
        ("ConvNeXt-Tiny", 55837121, "phase5_architectures_1m_seed4701/convnext_tiny"),
        ("ViT-BASE", read_json(PHASE6 / "comparison/model_1_vit_base.json")["parameter_count"],
         f"{PHASE6.name}/vit"),
    ]
    for label, parameters, run in configurations:
        data = read_json(RUNS / run / "status.json")
        assert data["status"] == "complete" and data["examples_seen"] == 1000000
        record(RUNS / run / "manifest.json")
        rows.append(f"{label} & {parameters / 1e6:.2f} & {data['best_step'] * 32 / 1000:.0f} & {data['gpu_hours']:.2f} \\")
    (HERE / "cost_table.tex").write_text("\n".join(row + chr(92) for row in rows) + "\n")


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
    architecture_comparison()
    budget_comparison()
    amplitude_response()
    cost_table()
    (HERE / "figure_provenance.json").write_text(json.dumps(SOURCES, indent=2) + "\n")


if __name__ == "__main__":
    main()
