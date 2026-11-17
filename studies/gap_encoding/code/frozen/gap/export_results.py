"""Export the audited gap confirmation without rerunning inference."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CAMPAIGN = ROOT / 'cw_real_data_acq/studies/o3_20260917/paper_extension_20261003_v1/gap_confirmation_20261005_v1'
MODELS = ['vit', 'constant_validity', 'continued', 'augmentation', 'masked', 'resnet', 'power']
LABELS = ['Original ViT', 'Constant validity', 'Complete-data training', 'Gap training', 'Gap training + masking', 'ResNet-50', 'Power']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit = json.loads((CAMPAIGN / 'review_20261006/verification.json').read_text())
    assert audit['status'] == 'verified_saved_results' and audit['checked_chunks'] == 3200
    assert audit['bootstrap_replays'] == 52
    summary_path = CAMPAIGN / 'production/summary.json'
    assert digest(summary_path) == audit['summary_sha256']
    assert digest(CAMPAIGN / 'manifest.json') == audit['manifest_sha256']
    for geometry, expected in audit['completions_sha256'].items():
        assert digest(CAMPAIGN / 'production' / f'geometry-{geometry}' / 'completion.json') == expected
    summary = json.loads(summary_path.read_text())
    rows = {(row['geometry'], row['model'], row['condition']): row for row in summary['rows']}
    plt.rcParams.update({'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(2, 1, figsize=(3.5, 4.5), constrained_layout=True, sharex=True)
    exported = []
    for schedule, axis in enumerate(axes):
        for band, (frequency, color, marker) in enumerate(((500, '#0072B2', 'o'), (534, '#D55E00', 's'))):
            geometry = schedule*2+band
            for model, family in enumerate(MODELS):
                row = rows[geometry, family, 'gapped']
                contrast = summary['comparisons'][f'{geometry}-{family}-gap_loss']
                assert contrast['depths'] == ['3.0', '8.0', '11.0', '20.0']
                np.testing.assert_array_equal(contrast['point'][1][1:], row['recovery'])
                low, high = np.asarray(contrast['model_nested_95'][1][3])*100
                point = row['recovery'][2]*100
                position = model+(band-.5)*.25
                axis.hlines(position, low, high, color=color, linewidth=.9)
                axis.plot(point, position, marker=marker, markersize=3.4, markerfacecolor='white' if band else color,
                          markeredgecolor=color, linestyle='none', label=f'{frequency} Hz' if model==0 else None)
                exported.append(dict(schedule='AB'[schedule], frequency=frequency, model=family,
                    pdet_D11_percent=point, nested_low_percent=low, nested_high_percent=high,
                    fap_percent=row['fap']*100, fap_low_percent=row['fap_cp95'][0]*100,
                    fap_high_percent=row['fap_cp95'][1]*100,
                    complete_pdet_D11_percent=rows[geometry, family, 'complete']['recovery'][2]*100))
        axis.set(yticks=range(len(MODELS)), yticklabels=LABELS, xlim=(-2, 102), ylim=(6.55, -.7),
                 title=f'Schedule {"AB"[schedule]}: 145/224 live SFTs')
        axis.grid(axis='x', alpha=.2)
        axis.spines[['right', 'top']].set_visible(False)
    axes[0].legend(loc='upper right', fontsize=6.5, frameon=False)
    axes[1].set_xlabel(r'Detection probability at $D=11$ [%]')
    figure.savefig(HERE / 'gap_encoding_confirmation.pdf')
    figure.savefig(HERE / 'gap_encoding_confirmation.png', dpi=220)
    plt.close(figure)
    with (HERE / 'gap_encoding_confirmation.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    (HERE / 'provenance.json').write_text(json.dumps(dict(
        manifest_sha256=audit['manifest_sha256'], summary_sha256=audit['summary_sha256'],
        audit_sha256=digest(CAMPAIGN / 'review_20261006/verification.json'),
        script_sha256=digest(Path(__file__)), rows=len(exported), depth=11,
        figure_sha256=digest(HERE / 'gap_encoding_confirmation.pdf'),
        scope='Single-initialization Gaussian confirmation; separately calibrated nominal 1% thresholds. Pointwise nested intervals include calibration and source sampling, not training variability or simultaneous coverage.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
