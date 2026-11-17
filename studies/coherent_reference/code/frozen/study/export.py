"""Export a common-window comparison from audited, independent populations."""

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[4]
HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def wilson(fraction,count):
    quantile=norm.ppf(.975)
    center=(fraction+quantile**2/(2*count))/(1+quantile**2/count)
    half=quantile*np.sqrt(fraction*(1-fraction)/count+quantile**2/(4*count**2))/(1+quantile**2/count)
    return center-half,center+half


def main():
    operations=ROOT/"tsubame_pipeline/artifacts/operations"
    weave=operations/"weave-injections-20261002/results_review_20261004"
    neural=operations/"retention-window-20260925/retrieved-production-20260928/retwin_20260925_window_rectangular.8781593/evaluation"
    for directory,filename in ((weave,"analysis_completion.json"),(neural,"completion.json")):
        for name,checksum in read(directory/filename)["hashes"].items():
            if digest(directory/name)!=checksum: raise ValueError("Archived figure input changed")
    manifest=read(neural/"manifest.json")
    weave_config=read(weave/"config.json")
    if manifest["benchmark"]["config"]!=weave_config["benchmark"]["config"]:
        raise ValueError("Common-window benchmark geometries differ")
    depths=np.asarray(manifest["depths"])
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42})
    figure,axis=plt.subplots(figsize=(3.45,2.9),layout="constrained")
    output={}
    with np.load(neural/"scores.npz") as scores:
        thresholds=np.quantile(scores["calibration"],.99,axis=-1,method="higher")
        fractions=np.stack([(scores[f"depth_{depth}"]>thresholds[:,None]).mean(axis=-1) for depth in depths])
        noise=(scores["noise"]>thresholds[:,None]).mean(axis=-1)
        output["neural"]=dict(depths=depths.tolist(),pdet=fractions.tolist(),fap=noise.tolist(),thresholds=thresholds.tolist())
        for index,(label,colour) in enumerate((("ViT-BASE","#0072B2"),("ResNet-50","#D55E00"))):
            lower,upper=wilson(fractions[:,index],2048)
            axis.plot(depths,100*fractions[:,index],".-",color=colour,label=label,ms=3,lw=1)
            axis.fill_between(depths,100*lower,100*upper,color=colour,alpha=.12)
    summary=read(weave/"summary.json")
    points=summary["rows"]
    axis.plot([row["depth"] for row in points],[100*row["pdet"] for row in points],"o-",ms=3,lw=1,color="#009E73",label="WEAVE (blind)")
    axis.fill_between([row["depth"] for row in points],[100*row["wilson_lower"] for row in points],
                      [100*row["wilson_upper"] for row in points],color="#009E73",alpha=.15)
    reference=ROOT/"DL_detectors/studies/matched_filter_20260924/runs/known_parameter_population"
    known=read(reference/"summary.json")["summary"]
    with np.load(reference/"scores.npz") as scores:
        np.testing.assert_array_equal((scores["signals"]>known["threshold"]).mean(axis=0),known["pdet"])
    selection=np.asarray(known["depths"])<=65
    axis.plot(np.asarray(known["depths"])[selection],100*np.asarray(known["pdet"])[selection],"--",lw=1,color=".4",label=r"Supplied-parameter $2\mathcal{F}$")
    bounds=np.asarray(known["pdet_bootstrap95"])
    axis.fill_between(np.asarray(known["depths"])[selection],100*bounds[selection,0],100*bounds[selection,1],color=".4",alpha=.1)
    axis.axhline(90,color=".5",lw=.7,ls=":")
    axis.set(xlabel=r"Sensitivity depth $D$ [Hz$^{-1/2}$]",ylabel="Detection probability [%]",xlim=(0,65),ylim=(0,103))
    axis.grid(alpha=.15);axis.legend(fontsize=6.5,loc="lower right")
    figure.savefig(HERE/"blind_coherent_comparison.pdf")
    figure.savefig(HERE/"blind_coherent_comparison.png",dpi=200)
    plt.close(figure)
    shutil.copyfile(HERE/"blind_coherent_comparison.pdf",ROOT/"papers/cw_detection_ResNet/overleaf_sync/figures/blind_coherent_comparison.pdf")
    output["input_sha256"]={str(path.relative_to(ROOT)):digest(path) for path in
        (neural/"completion.json",neural/"scores.npz",weave/"analysis_completion.json",weave/"summary.json",reference/"summary.json",reference/"scores.npz")}
    output["figure_sha256"]=digest(HERE/"blind_coherent_comparison.pdf")
    (HERE/"provenance.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
