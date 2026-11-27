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
