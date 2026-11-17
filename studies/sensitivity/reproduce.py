"""Reproduce the four-method sensitivity figure and table from this bundle."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


PRIMARY = ('ResNet-50, mean', 'ResNet-50, frequency max', 'ViT-BASE', '10-bin power')
ARCHIVED = ('ResNet-50 / global mean', 'ResNet-50 / frequency max',
            'ViT-BASE adapter / full-band maximum', 'Fixed 10-bin band power')
REQUIRED = ('reproduce.py', 'code/frozen/sensitivity/make_figures.py',
            'inputs/all_models_comparison/metrics.csv',
            'inputs/residual_comparison/model_1_resnet50.json',
            'inputs/comparison/model_2_resnet50.json',
            'inputs/residual_comparison/model_2_resnext50_32x4d.json',
            'inputs/convnext_comparison/model_1_convnext_tiny.json',
            'inputs/comparison/model_1_vit_base.json', 'inputs/power/final.json',
            'expected/primary_results_table.tex',
            'expected/sensitivity_primary_compact.png')


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify_bundle(bundle):
    bundle = bundle.resolve()
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    if manifest['schema'] != 'cw-sensitivity-example-v1':
        raise ValueError('Unsupported bundle schema')
    if not set(REQUIRED) <= set(manifest['files']):
        raise ValueError('Incomplete bundle manifest')
    for name, entry in manifest['files'].items():
        path = (bundle / name).resolve()
        if (not path.is_relative_to(bundle) or not path.is_file()
                or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']):
            raise ValueError(f'Bundle verification failed: {name}')
    return manifest


def export_rows(source, target):
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [row for row in reader if row['model'] in ARCHIVED]
    if len(rows) != 68 or any(sum(row['model'] == label for row in rows) != 17 for label in ARCHIVED):
        raise ValueError('Expected 17 rows for each of four principal methods')
    with target.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def reproduce(bundle, output):
    if not __debug__:
        raise RuntimeError('Python optimization disables historical scientific assertions')
    bundle, output = bundle.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(bundle) or bundle.is_relative_to(output):
        raise ValueError('Choose a new output directory outside the bundle')
    verify_bundle(bundle)
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import matplotlib
    import matplotlib.image
    import matplotlib.pyplot as plt
    import numpy as np

    output.mkdir(parents=True)
    namespace = runpy.run_path(str(bundle / 'code/frozen/sensitivity/make_figures.py'))
    function = namespace['architecture_comparison']

    def compact_save(figure, name):
        figure.set_size_inches(7.05, 2.35)
        figure.tight_layout(pad=.35)
        figure.savefig(output / f'{name}.pdf')
        figure.savefig(output / f'{name}.png', dpi=220)
        plt.close(figure)

    function.__globals__.update(ROOT=bundle, PHASE6=bundle / 'inputs',
                                HERE=output, FIGURES=output, SOURCES={}, save=compact_save)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42})
    function(PRIMARY, 'sensitivity_primary_compact', 'primary_results_table.tex')
    if digest(output / 'primary_results_table.tex') != digest(bundle / 'expected/primary_results_table.tex'):
        raise ValueError('Regenerated manuscript table differs from archived rows')
    rows = export_rows(bundle / 'inputs/all_models_comparison/metrics.csv', output / 'sensitivity.csv')
    np.testing.assert_array_equal(
        matplotlib.image.imread(bundle / 'expected/sensitivity_primary_compact.png'),
        matplotlib.image.imread(output / 'sensitivity_primary_compact.png'))
    verify_bundle(bundle)
    report = {'status': 'summary_plot_reproduced', 'labels': ['fig:sensitivity', 'tab:results'],
              'csv_rows': len(rows), 'archived_summary_rows_checked': 102,
              'table_rows': 4, 'table_byte_identical': True, 'png_pixels_identical': True,
              'manifest_sha256': digest(bundle / 'MANIFEST.json'),
              'versions': {'python': sys.version, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
              'outputs_sha256': {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()},
              'scope': 'Saved-summary counts, fractions and intervals checked against the archived CSV; four-method plot and table regenerated. Raw scores, thresholds, Wilson intervals, bootstrap, generation and inference were not recomputed. PDF metadata may differ.'}
    (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reproduce(Path(__file__).resolve().parent, args.output)
