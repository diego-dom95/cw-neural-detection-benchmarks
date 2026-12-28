"""Replot the gap-encoding figure from the published summaries."""

import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import sys


def verify_bundle(bundle):
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / 'reproduce.py'))['verify_data'](root, bundle.name)
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    if manifest['schema'] != 'cw-gap-figure-example-v1':
        raise ValueError('Unsupported bundle schema')
    return manifest


def reproduce(bundle, output):
    if not __debug__:
        raise RuntimeError('Python optimization disables original scientific assertions')
    bundle, output = bundle.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(bundle) or bundle.is_relative_to(output):
        raise ValueError('Choose a new output directory outside the bundle')
    verify_bundle(bundle)
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import matplotlib
    import matplotlib.image
    import numpy as np

    output.mkdir(parents=True)
    namespace = runpy.run_path(str(bundle / 'code/frozen/gap/export_results.py'))
    function = namespace['main']
    function.__globals__['HERE'] = output
    function.__globals__['CAMPAIGN'] = bundle / 'inputs'
    function()
    expected = bundle / 'expected/gap_encoding_confirmation.csv'
    regenerated = output / expected.name
    if expected.read_bytes() != regenerated.read_bytes():
        raise ValueError('Regenerated numerical table differs from the archived table')
    with regenerated.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 28:
        raise ValueError('Unexpected numerical table size')
    np.testing.assert_array_equal(
        matplotlib.image.imread(bundle / 'expected/gap_encoding_confirmation.png'),
        matplotlib.image.imread(output / 'gap_encoding_confirmation.png'))
    verify_bundle(bundle)
    report = {'status': 'summary_plot_reproduced', 'label': 'fig:gap-encoding',
              'csv_rows': len(rows), 'csv_byte_identical': True, 'png_pixels_identical': True,
              'versions': {'python': sys.version, 'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
              'scope': 'Saved-summary plotting only. Original raw scores, bootstrap and waveform generation were not rerun. PDF metadata may differ.'}
    (output / 'REPRODUCTION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reproduce(Path(__file__).resolve().parent, args.output)
