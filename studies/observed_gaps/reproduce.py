"""Reproduce observed-gap sensitivity and false alarms from packaged saved scores."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify_bundle(bundle):
    bundle = bundle.resolve()
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    if manifest['schema'] != 'cw-observed-gap-example-v1':
        raise ValueError('Unsupported bundle schema')
    for name, entry in manifest['files'].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or not path.is_file():
            raise ValueError(f'Bundle path is missing or outside bundle: {name}')
        if digest(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
            raise ValueError(f'Bundle verification failed: {name}')
    return manifest


def check_scores(bundle, np, torch):
    campaign = bundle / 'inputs'
    summary = json.loads((campaign / 'production/summary.json').read_text())
    manifest = json.loads((campaign / 'manifest.json').read_text())
    depths = summary['depths']
    rows = {(row['geometry'], row['model'], row['condition']): row for row in summary['rows']}
    if len(rows) != 24 or len(summary['rows']) != 24 or len(manifest['geometries']) != 4:
        raise ValueError('Unexpected summary or geometry count')
    if list(depths) != [3, 8, 11, 20]:
        raise ValueError('Unexpected depth grid')
    records = []
    for geometry_index, geometry in enumerate(manifest['geometries']):
        directory = campaign / 'production' / f'geometry-{geometry_index}'
        scores = torch.load(directory / 'scores.pt', map_location='cpu', weights_only=True)
        expected_shapes = {'calibration': (3, 2, 10000), 'test': (3, 2, 10000),
                           'signals': (3, 2, 4, 256)}
        for split, shape in expected_shapes.items():
            if tuple(scores[split].shape) != shape or not torch.isfinite(scores[split]).all():
                raise ValueError(f'Unexpected score population: {geometry_index}/{split}')
        for model_index, family in enumerate(('vit', 'resnet', 'power')):
            uncertainty = json.loads((directory / f'paired-{family}.json').read_text())
            bounds = np.asarray(uncertainty['model_nested_95'])
            if bounds.shape != (2, 5, 2) or not np.isfinite(bounds).all():
                raise ValueError('Invalid archived interval shape or values')
            if np.any(bounds < 0) or np.any(bounds > 1) or np.any(bounds[..., 0] > bounds[..., 1]):
                raise ValueError('Invalid archived interval bounds')
            np.testing.assert_array_equal(np.asarray(uncertainty['depths'], dtype=float), depths)
            for condition_index, condition in enumerate(('complete', 'gapped')):
                archived = rows[geometry['name'], family, condition]
                calibration = scores['calibration'][model_index, condition_index].numpy()
                threshold = float(np.sort(calibration)[math.ceil(.99 * (len(calibration) - 1))])
                noise = scores['test'][model_index, condition_index].numpy()
                alarms = int(np.count_nonzero(noise > threshold))
                signals = scores['signals'][model_index, condition_index].numpy()
                recovered = np.count_nonzero(signals > threshold, axis=-1)
                recovery = recovered / signals.shape[-1]
                if (threshold != archived['threshold'] or alarms != archived['heldout_alarms']
                        or len(noise) != archived['heldout_count']
                        or len(calibration) != archived['calibration_count']
                        or alarms / len(noise) != archived['heldout_fap']):
                    raise ValueError('Threshold or held-out false alarms differ from archive')
                np.testing.assert_array_equal(recovery, archived['recovery'])
                np.testing.assert_array_equal(
                    np.concatenate(([alarms / len(noise)], recovery)), uncertainty['point'][condition_index])
                for depth_index, depth in enumerate(depths):
                    records.append({
                        'geometry': geometry['name'], 'model': family, 'condition': condition,
                        'depth': depth, 'threshold': threshold,
                        'calibration_count': len(calibration), 'heldout_count': len(noise),
                        'heldout_alarms': alarms, 'heldout_fap': alarms / len(noise),
                        'signal_count': signals.shape[-1], 'detections': int(recovered[depth_index]),
                        'pdet': float(recovery[depth_index]),
                        'pdet_lower95': float(bounds[condition_index, depth_index + 1, 0]),
                        'pdet_upper95': float(bounds[condition_index, depth_index + 1, 1]),
                    })
    return records


def reproduce(bundle, output):
    if not __debug__:
        raise RuntimeError('Python optimization disables archived scientific assertions')
    bundle, output = bundle.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(bundle) or bundle.is_relative_to(output):
        raise ValueError('Choose a new output directory outside the bundle')
    manifest = verify_bundle(bundle)
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import matplotlib
    import matplotlib.image
    import numpy as np
    import torch

    records = check_scores(bundle, np, torch)
    output.mkdir(parents=True)
    export = output / 'manuscript_export'
    (export / 'figures').mkdir(parents=True)
    namespace = runpy.run_path(str(bundle / 'code/frozen/observed/export_figures.py'))
    function = namespace['main']
    function.__globals__.update(HERE=output, CAMPAIGN=bundle / 'inputs', PAPER=export)
    function()
    table = output / 'observed_gap_fap_table.tex'
    for expected in ('observed_gap_fap_table.tex', 'manuscript_table.tex'):
        if digest(table) != digest(bundle / 'expected' / expected):
            raise ValueError('Reproduced native table differs from archive or manuscript')
    if len(table.read_text().splitlines()) != 4:
        raise ValueError('Unexpected false-alarm table size')
    if digest(table) != digest(export / table.name):
        raise ValueError('Isolated table export differs from reproduced table')
    figure = output / 'observed_gap_recovery.pdf'
    if digest(figure) != digest(export / 'figures' / figure.name):
        raise ValueError('Isolated figure export differs from reproduced figure')
    np.testing.assert_array_equal(
        matplotlib.image.imread(bundle / 'expected/observed_gap_recovery.png'),
        matplotlib.image.imread(output / 'observed_gap_recovery.png'))
    with (output / 'observed_gap_metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    verify_bundle(bundle)
    report = {
        'status': 'saved_score_figure_and_table_reproduced',
        'labels': ['fig:observed-gaps', 'tab:observed-gap-fap'],
        'thresholds_and_false_alarm_rows_recomputed': 24,
        'recovery_points_recomputed': len(records), 'native_table_rows': 4,
        'table_byte_identical': True, 'png_pixels_identical': True,
        'manifest_sha256': digest(bundle / 'MANIFEST.json'),
        'versions': {'python': sys.version, 'numpy': np.__version__,
                     'matplotlib': matplotlib.__version__, 'torch': torch.__version__},
        'outputs_sha256': {str(path.relative_to(output)): digest(path)
                           for path in sorted(output.rglob('*')) if path.is_file()},
        'scope': 'Saved aggregate score recomputation and archived-interval plotting. Gaussian noise with O3 schedules, not real strain. No bootstrap rerun, chunk reconstruction, waveform generation, training or inference. PDF metadata may differ.',
    }
    (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    if manifest.get('current_layout'):
        layout_source = 'code/frozen/observed/current_layout.py'
        required = {layout_source, *(f'expected/observed_gap_recovery_{carrier}.png' for carrier in (500, 534))}
        if not required <= manifest['files'].keys():
            raise ValueError('Current-layout files missing from manifest')
        saved = output / 'saved_scores'
        saved.mkdir()
        for name in ('REPRODUCTION.json', 'observed_gap_metrics.csv'):
            (saved / name).write_bytes((output / name).read_bytes())
        (output / 'REPRODUCTION.json').write_text(
            json.dumps(dict(report, status='pending_current_layout'), indent=2) + '\n')
        layout = runpy.run_path(str(bundle / layout_source))['main']
        layout.__globals__.update(RESULTS=saved, HERE=output, PAPER_ROOT=output)
        layout()
        for carrier in (500, 534):
            name = f'observed_gap_recovery_{carrier}.png'
            np.testing.assert_array_equal(matplotlib.image.imread(bundle / 'expected' / name),
                                          matplotlib.image.imread(output / name))
        report['current_layout_png_pixels_identical'] = True
        report['technical_record_layout'] = 'observed_gap_recovery_534.png'
        report['outputs_sha256'] = {str(path.relative_to(output)): digest(path)
                                    for path in sorted(output.rglob('*'))
                                    if path.is_file() and path != output / 'REPRODUCTION.json'}
        verify_bundle(bundle)
        (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reproduce(Path(__file__).resolve().parent, args.output)
