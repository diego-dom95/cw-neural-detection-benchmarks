def metric(report, model, depth):
    matches = [row for row in report['metrics'] if row['analysis'] == 'independent_calibration'
               and row['model'] == model and row['metric'] == 'pdet' and row['depth'] == depth]
    if len(matches) != 1:
        raise ValueError('Expected exactly one recovery metric')
    row = matches[0]
    if row['fraction'] != row['exceedances'] / row['count']:
        raise ValueError('Recovery fraction differs from archived counts')
    return row


def frequency_figure(inputs):
    paths = {
        20: 'frequency-transfer/analysis/analysis.json',
        60: 'completed_20260923/analysis/f60_full/analysis.json',
        100: 'completed_20260923/analysis/f100_full/analysis.json',
        200: 'completed_20260923/analysis/f200_full/analysis.json',
        500: 'physics-f500-control/analysis/analysis.json',
        740: 'frequency-transfer/f740/analysis/analysis.json',
    }
    reports = {frequency: inputs.read(OPERATIONS / path) for frequency, path in paths.items()}
    figure, axis = plt.subplots(figsize=(3.4, 3.25), layout='constrained')
    plotted = []
    for depth, label_height in [(8, 1.04), (11, .90), (15, .64)]:
        for model, label, color, marker in [('resnet_fp32', 'ResNet-50', '#b65426', 's'),
                                           ('vit_fp32', 'ViT-BASE', '#1565a0', 'o')]:
            rows = [metric(report, model, depth) for report in reports.values()]
            values = [row['fraction'] for row in rows]
            low = [row['nested_low'] for row in rows]
            high = [row['nested_high'] for row in rows]
            axis.vlines(list(paths), low, high, color=color, linewidth=.9)
            axis.plot(list(paths), values, linestyle='none', marker=marker,
                      markersize=4 if model == 'resnet_fp32' else 3,
                      markerfacecolor='none' if model == 'resnet_fp32' else color,
                      color=color, label=label if depth == 8 else None)
            plotted.append(dict(model=model, depth=depth, frequencies=list(paths), values=values,
                                low=low, high=high, counts=[row['count'] for row in rows]))
        axis.text(140, label_height, f'$D={depth}$', ha='center', va='bottom', fontsize=8)
    axis.set(xscale='log', xlim=(16, 920), ylim=(0, 1.115),
             xlabel='Carrier frequency [Hz]', ylabel=r'Detection probability $p_{\rm det}$')
    axis.set_xticks(list(paths), labels=[str(frequency) for frequency in paths])
    axis.grid(alpha=.16)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(handles[::-1], labels[::-1], loc='lower left', frameon=False)
    return figure, plotted
