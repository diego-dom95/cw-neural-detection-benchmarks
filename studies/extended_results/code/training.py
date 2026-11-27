def training_figure(result):
    depths = np.asarray(result['depths'], dtype=float)
    points = np.asarray(result['point'])
    figure, axes = plt.subplots(1, 2, figsize=(7.05, 2.55), sharex=True, sharey=True)
    recorded = {}
    for (label, family), color in zip(result['families'].items(), ['#0072B2', '#D55E00', '#009E73']):
        indices = [index for index, entry in enumerate(result['entries'])
                   if entry['family'] == FAMILY_NAMES[label]]
        assert len(indices) == (1 if label == 'Power' else family['n_training_seeds'])
        mean = np.asarray(family['mean'])[1:]
        individual = points[indices, 1:]
        np.testing.assert_allclose(mean, individual.mean(axis=0), rtol=0, atol=1e-15)
        bounds = np.asarray([family['seed_min'], family['seed_max']]).T[1:]
        interval = np.asarray(family['fixed_checkpoints_nested_95'])[1:]
        np.testing.assert_array_equal(bounds[:, 0], individual.min(axis=0))
        np.testing.assert_array_equal(bounds[:, 1], individual.max(axis=0))
        if len(indices) > 1:
            for values in individual:
                axes[0].plot(depths, values, color=color, alpha=.45, linewidth=.65)
            axes[0].fill_between(depths, bounds[:, 0], bounds[:, 1], color=color, alpha=.14, linewidth=0)
        for axis in axes:
            axis.plot(depths, mean, '.-', color=color, label=label, linewidth=1.2, markersize=3)
        axes[1].fill_between(depths, interval[:, 0], interval[:, 1], color=color, alpha=.16, linewidth=0)
        recorded[label] = dict(mean=mean.tolist(), individual=individual.tolist(),
                               range=bounds.tolist(), sampling_interval=interval.tolist())
    for axis in axes:
        axis.set(xlim=(7, 15), ylim=(.42, 1.015), xticks=[7, 9, 11, 13, 15],
                 xlabel=r'Sensitivity depth $D$ [Hz$^{-1/2}$]')
        axis.axhline(.9, color='.45', linestyle=':', linewidth=.7)
        axis.grid(alpha=.18)
    axes[0].set(ylabel=r'Detection probability $p_{\rm det}$',
                title='(a) Variation across three training runs')
    axes[1].set_title('(b) Calibration and test uncertainty (95%)')
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=7)
    figure.subplots_adjust(left=.085, right=.99, top=.89, bottom=.29, wspace=.10)
    return figure, dict(depths=depths.tolist(), families=recorded, displayed_depth_range=[7, 15])
