"""Export journal-sized figures from verified, immutable fixed-SNR evidence."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / "tsubame_pipeline/artifacts/operations/fixed-snr-sky-20261002"
PAPER = HERE.parents[1] / "overleaf_sync"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = {}
    for directory in (SOURCE / "sky_analysis_v1", SOURCE / "results/analysis"):
        record = json.loads((directory / "completion.json").read_text())
        for name, expected in record["hashes"].items():
            path = directory / name
            if digest(path) != expected:
                raise ValueError(f"Changed analyzed evidence: {path}")
            checks[str(path.relative_to(ROOT))] = expected
    verification = json.loads((SOURCE / "sky_analysis_v1/verification.json").read_text())
    for name, expected in verification["source_hashes"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Changed source: {name}")
    if verification["source_count"] != 14400 or verification["sources_per_cell"] != 200:
        raise ValueError("Wrong sky population")
    with (SOURCE / "sky_analysis_v1/physical_profiles.csv").open() as handle:
        profiles = list(csv.DictReader(handle))
    summary = json.loads((SOURCE / "results/analysis/summary.json").read_text())
    np.testing.assert_allclose(summary["pdet"][1], [8287/14400,6044/14400,7259/14400],rtol=0,atol=1e-14)
    models = ("ViT-BASE", "ResNet-50 frequency-max", "10-bin power")
    labels = ("ViT-BASE", "ResNet-50", "Power")
    colors = ("#0072B2", "#D55E00", "#555555")
    plt.rcParams.update({"font.size":7.5,"axes.labelsize":7.5,"axes.titlesize":8,
                         "legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,
                         "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    figure, axes = plt.subplots(2,2,figsize=(3.45,3.55),sharey=True)
    variables = (("sin_declination",r"$\sin\delta$","Declination"),
                 ("absolute_cosiota",r"$|\cos\iota|$","Orientation"),
                 ("maximum_track_excursion_bins","Track excursion [bins]","Frequency motion"),
                 ("H1_SNR_squared_fraction",r"H1 fraction of $\rho_{\rm in}^2$","Detector balance"))
    available = {row["variable"] for row in profiles}
    if {entry[0] for entry in variables} != available:
        raise ValueError(f"Unexpected profile names: {available}")
    for axis, (variable, xlabel, title) in zip(axes.flat, variables):
        for model, label, color in zip(models,labels,colors):
            rows = [row for row in profiles if row["variable"] == variable and float(row["snr"]) == 22 and row["model"] == model]
            values = np.array([[float(row[key]) for key in ("x","recovery","lower95","upper95")] for row in rows])
            axis.errorbar(values[:,0],values[:,1]*100,
                          yerr=100*np.vstack((values[:,1]-values[:,2],values[:,3]-values[:,1])),
                          color=color,label=label,fmt="o-",markersize=2.7,linewidth=.9,capsize=1.6)
        axis.set(xlabel=xlabel,title=title,ylim=(0,100),yticks=[0,25,50,75,100])
        axis.grid(alpha=.17)
    axes[0,0].set_ylabel("Detection probability [%]")
    axes[1,0].set_ylabel("Detection probability [%]")
    figure.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,
                  columnspacing=.8,handlelength=1.5)
    figure.tight_layout(rect=(0,0,1,.93),pad=.7,h_pad=1,w_pad=.7)
    for suffix in ("pdf","png"):
        figure.savefig(HERE / f"fixed_snr_profiles.{suffix}",dpi=220)
    plt.close(figure)
    rates = np.asarray(summary["sky_pdet"])
    if rates.shape != (3,3,6,12):
        rates = rates.reshape(3,3,6,12)
    longitude = np.pi-(np.arange(12)+.5)*np.pi/6
    order = np.argsort(longitude)
    figure = plt.figure(figsize=(7,2.15),layout="constrained")
    axes = []
    for method, label in enumerate(labels):
        axis = figure.add_subplot(1,3,method+1,projection="mollweide")
        artist = axis.pcolormesh(np.linspace(-np.pi,np.pi,13),np.arcsin(np.linspace(-1,1,7)),
                                rates[1,method][:,order]*100,vmin=20,vmax=80,cmap="viridis",shading="flat")
        axis.set_title(label)
        axis.set_xticks([-np.pi/2,0,np.pi/2],labels=["18h","12h","6h"])
        axis.set_yticks(np.deg2rad([-60,-30,0,30,60]),labels=["",r"$-30^\circ$","0",r"$30^\circ$",""])
        axis.grid(alpha=.3)
        axes.append(axis)
    figure.colorbar(artist,ax=axes,orientation="horizontal",shrink=.55,pad=.08,
                    label=r"Detection probability [%], $\rho_{\rm in}=22$")
    for suffix in ("pdf","png"):
        figure.savefig(HERE / f"fixed_snr_sky.{suffix}",dpi=220)
    plt.close(figure)
    for name in ("fixed_snr_profiles.pdf","fixed_snr_sky.pdf"):
        (PAPER / "figures" / name).write_bytes((HERE / name).read_bytes())
    (HERE / "provenance.json").write_text(json.dumps(dict(status="verified_export",
        source_hashes=checks,script_sha256=digest(Path(__file__)),
        outputs={name:digest(HERE/name) for name in ("fixed_snr_profiles.pdf","fixed_snr_sky.pdf")}),indent=2)+"\n")


if __name__ == "__main__":
    main()
