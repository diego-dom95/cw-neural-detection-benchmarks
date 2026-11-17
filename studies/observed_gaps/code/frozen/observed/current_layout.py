import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
PAPER_ROOT = HERE.parents[1]
RESULTS = PAPER_ROOT / "reproducibility/verification/observed_gaps_20261008/results"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = RESULTS / "observed_gap_metrics.csv"
    receipt = json.loads((RESULTS / "REPRODUCTION.json").read_text())
    if receipt["status"] != "saved_score_figure_and_table_reproduced":
        raise ValueError("Require the verified saved-score reproduction")
    if digest(source) != receipt["outputs_sha256"][source.name]:
        raise ValueError("Verified metric export has changed")
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise ValueError("Expected 96 observed-gap recovery points")
    for row in rows:
        if float(row["pdet"]) != int(row["detections"]) / int(row["signal_count"]):
            raise ValueError("Recovery does not match counts")
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    families = ("vit", "resnet", "power")
    labels = ("ViT-BASE", "ResNet-50", "Power")
    handles = [Line2D([], [], color=f"C{index}", label=label)
               for index, label in enumerate(labels)]
    handles += [Line2D([], [], color=".2", linestyle=style, label=label)
                for style, label in (("-", "Complete"), ("--", "Observed gaps"))]
    output_hashes = {}
    plotted = []
    for carrier in (500, 534):
        figure, axes = plt.subplots(2, 1, figsize=(3.35, 3.55), sharex=True, sharey=True)
        for axis, (window, live) in zip(axes, (("window-09-crop-00", 119),
                                             ("window-08-crop-01", 172))):
            geometry = f"{window}/{carrier}Hz"
            for model_index, family in enumerate(families):
                for condition in ("complete", "gapped"):
                    selected = sorted((row for row in rows if row["geometry"] == geometry
                                       and row["model"] == family
                                       and row["condition"] == condition),
                                      key=lambda row: float(row["depth"]))
                    depths = [float(row["depth"]) for row in selected]
                    if depths != [3, 8, 11, 20]:
                        raise ValueError(f"Incomplete series: {geometry}/{family}/{condition}")
                    recovery = [100 * float(row["pdet"]) for row in selected]
                    lower = [100 * float(row["pdet_lower95"]) for row in selected]
                    upper = [100 * float(row["pdet_upper95"]) for row in selected]
                    axis.plot(depths, recovery, color=f"C{model_index}", marker="o",
                              markersize=2.5, linewidth=1,
                              linestyle="-" if condition == "complete" else "--")
                    axis.fill_between(depths, lower, upper, color=f"C{model_index}", alpha=.09)
                    plotted.extend(selected)
            axis.set(title=f"{carrier} Hz; {live}/224 live SFTs", ylim=(-2, 103),
                     xlim=(2.5, 20.5), xticks=[3, 8, 11, 20], yticks=[0, 50, 100])
            axis.axhline(90, color=".6", linestyle=":", linewidth=.6)
            axis.grid(alpha=.18)
            axis.tick_params(labelsize=7)
        axes[-1].set_xlabel(r"Sensitivity depth $D$ [Hz$^{-1/2}$]")
        figure.supylabel("Detection probability [%]", x=.015, fontsize=7)
        figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                      fontsize=6.5, columnspacing=1.1, handlelength=2)
        figure.subplots_adjust(left=.16, right=.985, bottom=.13, top=.80, hspace=.32)
        for extension in ("pdf", "png"):
            output = HERE / f"observed_gap_recovery_{carrier}.{extension}"
            figure.savefig(output, dpi=220)
            output_hashes[output.name] = digest(output)
        plt.close(figure)
    if len(plotted) != len(rows) or {tuple(row.values()) for row in plotted} != {
            tuple(row.values()) for row in rows}:
        raise ValueError("Figure split does not preserve all input points")
    (HERE / "figure_provenance.json").write_text(json.dumps({
        "source": str(source.relative_to(PAPER_ROOT)), "source_sha256": digest(source),
        "reproduction_sha256": digest(RESULTS / "REPRODUCTION.json"),
        "exporter_sha256": digest(Path(__file__)), "outputs_sha256": output_hashes,
        "points_preserved": len(plotted),
        "scope": "Display-only split by carrier; counts, thresholds and intervals unchanged."
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
