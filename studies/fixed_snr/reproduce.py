"""Reproduce one extended study from an integrity-checked, read-only bundle."""

import argparse
import hashlib
import json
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


def contained(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe relative path: {name}')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes bundle: {name}')
    return path


def verify_bundle(bundle):
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    if manifest['schema'] != 'cw-extended-example-v1':
        raise ValueError('Unsupported bundle schema')
    if manifest['study'] not in ('phase_spin', 'coherent_reference', 'fixed_snr'):
        raise ValueError('Unsupported study')
    expected_figures = {
        'phase_spin': ['signal_phase_sensitivity', 'd90_spindown'],
        'coherent_reference': ['blind_coherent_comparison'],
        'fixed_snr': ['fixed_snr_profiles', 'fixed_snr_sky'],
    }
    if manifest['figures'] != expected_figures[manifest['study']]:
        raise ValueError('Unexpected figure list')
    required = {'reproduce.py', 'code/frozen/study/export.py'}
    required.update(f'expected/{name}.{suffix}' for name in manifest['figures'] for suffix in ('png', 'pdf'))
    if not required <= manifest['files'].keys():
        raise ValueError('Incomplete manifest')
    for name, entry in manifest['files'].items():
        path = contained(bundle, name)
        if not path.is_file() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Bundle verification failed: {name}')
    for name in manifest['paths'].values():
        contained(bundle / 'inputs', name)
    return manifest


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
    import matplotlib.pyplot as plt
    import numpy as np

    output.mkdir(parents=True)
    namespace = runpy.run_path(str(bundle / 'code/frozen/study/export.py'))
    paths = {key: contained(bundle / 'inputs', name) for key, name in manifest['paths'].items()}
    numerical = {}
    if manifest['study'] == 'phase_spin':
        phase, phase_arrays = namespace['load_analysis'](paths['phase_spin'] / 'phase/analysis')
        spin, spin_arrays = namespace['load_analysis'](paths['phase_spin'] / 'spin/analysis')
        plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                             'ytick.labelsize': 7, 'lines.linewidth': 1.2, 'pdf.fonttype': 42})
        namespace['phase_figure'](phase, phase_arrays, output)
        namespace['spin_figure'](spin, spin_arrays, output)
        numerical = namespace['numerical_summary'](phase, phase_arrays, spin, spin_arrays)
        expected = json.loads((bundle / 'expected/reported_numbers.json').read_text())
        if numerical != expected:
            raise ValueError('Recomputed phase/spin numbers differ from the manuscript export')
        (output / 'reported_numbers.json').write_text(json.dumps(numerical, indent=2) + '\n')
    elif manifest['study'] == 'coherent_reference':
        mirror = output / 'isolated_workspace'
        (mirror / 'papers/cw_detection_ResNet/overleaf_sync/figures').mkdir(parents=True)
        for name in ('tsubame_pipeline', 'DL_detectors'):
            (mirror / name).symlink_to(bundle / 'inputs' / name, target_is_directory=True)
        function = namespace['main']
        function.__globals__.update(ROOT=mirror, HERE=output)
        function()
        actual = json.loads((output / 'provenance.json').read_text())
        expected = json.loads((bundle / 'expected/provenance.json').read_text())
        if actual['neural'] != expected['neural'] or actual['input_sha256'] != expected['input_sha256']:
            raise ValueError('Coherent comparison differs from the archived numerical export')
        numerical = {'neural_thresholds_and_recovery_match': True,
                     'known_parameter_score_check': True, 'weave_bootstrap_rerun': False}
    else:
        export = output / 'manuscript_export'
        (export / 'figures').mkdir(parents=True)
        function = namespace['main']
        function.__globals__.update(ROOT=bundle / 'inputs', HERE=output, SOURCE=paths['sky'], PAPER=export)
        function()
        numerical = {'archived_source_hash_checks': True, 'sky_cells': 72,
                     'sources_per_cell': 200, 'new_score_recomputation': False}
    for name in manifest['figures']:
        np.testing.assert_array_equal(matplotlib.image.imread(bundle / 'expected' / f'{name}.png'),
                                      matplotlib.image.imread(output / f'{name}.png'))
    verify_bundle(bundle)
    report = {'status': 'reproduced', 'study': manifest['study'], 'labels': manifest['labels'],
              'png_pixels_identical': True, 'numerical_checks': numerical,
              'versions': {'python': sys.version, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
              'manifest_sha256': digest(bundle / 'MANIFEST.json'), 'scope': manifest['scope'],
              'outputs_sha256': {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()}}
    (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'study': manifest['study'], 'status': report['status']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reproduce(Path(__file__).resolve().parent, args.output)
