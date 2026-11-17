"""Export the verified observed-mask Gaussian comparison for the manuscript."""

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PAPER = HERE.parents[1] / 'overleaf_sync'
CAMPAIGN = ROOT / 'cw_real_data_acq/studies/o3_20260917/paper_extension_20261003_v1/gap_pilot_20261004_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    verified = read(CAMPAIGN / 'review_20261005/verification.json')
    if verified['status'] != 'verified_saved_results':
        raise ValueError('Require completed result verification')
    for name, expected in verified['analysis_sha256'].items():
        if digest(CAMPAIGN / name) != expected:
            raise ValueError('Audited analysis changed')
    summary = read(CAMPAIGN / 'production/summary.json')
    manifest = read(CAMPAIGN / 'manifest.json')
    if digest(CAMPAIGN / 'manifest.json') != verified['manifest_sha256']:
        raise ValueError('Manifest changed')
    rows = {(row['geometry'], row['model'], row['condition']): row for row in summary['rows']}
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(2, 2, figsize=(6.9, 4.55), sharex=True, sharey=True, layout='constrained')
    families = ['vit', 'resnet', 'power']
    labels = ['ViT-BASE', 'ResNet-50', 'Ten-bin power']
    table_rows, provenance = [], {}
    for geometry_index, geometry in enumerate(manifest['geometries']):
        directory = CAMPAIGN / 'production' / f'geometry-{geometry_index}'
        completion = read(directory / 'completion.json')
        if digest(directory / 'completion.json') != verified['completions_sha256'][str(geometry_index)]:
            raise ValueError('Completion changed')
        if digest(directory / 'scores.pt') != completion['hashes']['scores.pt']:
            raise ValueError('Aggregate scores changed')
        scores = torch.load(directory / 'scores.pt', map_location='cpu', weights_only=True)
        axis = axes.flat[geometry_index]
        for model_index, family in enumerate(families):
            uncertainty = read(directory / f'paired-{family}.json')
            for condition_index, condition in enumerate(('complete', 'gapped')):
                calibration = scores['calibration'][model_index, condition_index].numpy()
                threshold = float(np.quantile(calibration, .99, method='higher'))
                values = (scores['signals'][model_index, condition_index].numpy() > threshold).mean(-1)
                archived = rows[geometry['name'], family, condition]
                assert threshold == archived['threshold']
                np.testing.assert_array_equal(values, archived['recovery'])
                bounds = np.asarray(uncertainty['model_nested_95'][condition_index])[1:]
                axis.plot(summary['depths'], 100*values, color=f'C{model_index}', marker='o', markersize=3,
                          linewidth=1.1, linestyle='-' if condition_index == 0 else '--')
                axis.fill_between(summary['depths'], 100*bounds[:, 0], 100*bounds[:, 1], color=f'C{model_index}', alpha=.09)
        live = geometry['live_slots'][0]
        frequency = geometry['name'].split('/')[1].removesuffix('Hz')
        axis.set(title=f'{frequency} Hz; {live}/224 live SFTs', ylim=(-2, 103), xlim=(2.5, 20.5), xticks=[3, 8, 11, 20])
        axis.axhline(90, color='.6', linestyle=':', linewidth=.7)
        axis.grid(alpha=.18)
        table_rows.append(f"{live} & {frequency} & " + ' & '.join(
            f"{100*rows[geometry['name'], family, 'gapped']['heldout_fap']:.2f}" for family in families) + r' \\')
        provenance[geometry['name']] = dict(scores_sha256=digest(directory / 'scores.pt'),
            completion_sha256=digest(directory / 'completion.json'), start_gps=geometry['epochs'][0],
            reference_epoch=geometry['config']['reference_epoch'], live_slots=geometry['live_slots'])
    for axis in axes[-1]:
        axis.set_xlabel(r'Sensitivity depth $D$ [Hz$^{-1/2}$]')
    for axis in axes[:, 0]:
        axis.set_ylabel('Detection probability [%]')
    handles = [Line2D([], [], color=f'C{index}', label=label) for index, label in enumerate(labels)]
    handles += [Line2D([], [], color='.2', linestyle=style, label=label) for style, label in
                (('-', 'Complete'), ('--', 'Observed gaps'))]
    figure.legend(handles=handles, loc='outside upper center', ncol=5, frameon=False, fontsize=7)
    figure.savefig(HERE / 'observed_gap_recovery.pdf')
    figure.savefig(HERE / 'observed_gap_recovery.png', dpi=200)
    plt.close(figure)
    table = '\n'.join(table_rows)+'\n'
    (HERE / 'observed_gap_fap_table.tex').write_text(table)
    shutil.copy2(HERE / 'observed_gap_recovery.pdf', PAPER / 'figures/observed_gap_recovery.pdf')
    shutil.copy2(HERE / 'observed_gap_fap_table.tex', PAPER / 'observed_gap_fap_table.tex')
    (HERE / 'provenance.json').write_text(json.dumps(dict(inputs=provenance,
        verification_sha256=digest(CAMPAIGN / 'review_20261005/verification.json'),
        summary_sha256=digest(CAMPAIGN / 'production/summary.json'),
        exporter_sha256=digest(Path(__file__)), figure_sha256=digest(HERE / 'observed_gap_recovery.pdf'),
        table_sha256=digest(HERE / 'observed_gap_fap_table.tex')), indent=2)+'\n')


if __name__ == '__main__':
    main()
