"""One entry point for the saved-result studies in the paper companion."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def safe_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or relative == Path('.'):
        raise ValueError(f'Unsafe bundle path: {name}')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Bundle path escapes its root: {name}')
    return path


def datasets(folder):
    """Find measurements, observing masks and numerical reference tables."""
    for path in (folder / 'inputs').rglob('*'):
        if not path.is_file() or path.name in {'config.json', 'completion.json', 'verification.json'}:
            continue
        if path.suffix in {'.csv', '.npz', '.pt'}:
            yield path
        elif path.suffix == '.json' and (
                folder.name == 'extended_results'
                or path.match('model_*.json') or path.name == 'final.json'
                or path.name == 'summary.json' or path.match('paired-*.json')
                or path == folder / 'inputs/manifest.json'):
            yield path
    references = {'coherent_reference': 'provenance.json',
                  'gap_encoding': 'gap_encoding_confirmation.csv',
                  'phase_spin': 'reported_numbers.json'}
    if folder.name in references:
        yield folder / 'expected' / references[folder.name]


def verify_data(root, study=None):
    root = root.resolve()
    manifest = json.loads((root / 'MANIFEST.json').read_text())
    if manifest.get('schema') != 'cw-numerical-data-v1' or not manifest.get('files'):
        raise ValueError('Missing or unsupported numerical data manifest')
    base = root / 'studies'
    folders = [safe_path(base, study)] if study else base.iterdir()
    required = {str(path.relative_to(root)) for folder in folders if folder.is_dir()
                for path in datasets(folder)}
    files = {name: entry for name, entry in manifest['files'].items()
             if study is None or name.startswith(f'studies/{study}/')}
    if not files:
        raise ValueError('No numerical datasets listed for this study')
    if required != files.keys():
        changed = sorted(required ^ files.keys())
        raise ValueError(f'Data manifest differs from the published files: {changed}')
    for name, entry in files.items():
        path = safe_path(root, name)
        if not path.is_file() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'Numerical data changed: {name}')


def verify(root):
    root = root.resolve()
    verify_data(root)
    studies = json.loads((root / 'studies.json').read_text())
    for name, study in studies.items():
        script = safe_path(root, study['script'])
        if (Path(name).name != name or name in ('', '..') or not script.is_file()
                or script != root / 'studies' / name / 'reproduce.py'):
            raise ValueError(f'Invalid study entry point: {name}')
    return studies


def run(root, selected, output):
    if not __debug__:
        raise RuntimeError('Run without Python optimization; historical checks use assertions')
    root, output = root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Use a new output directory outside the companion repository')
    studies = verify(root)
    names = list(studies) if selected == 'all' else [selected]
    if any(name not in studies for name in names):
        raise ValueError(f'Unknown study: {selected}')
    output.mkdir(parents=True)
    environment = dict(os.environ, MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                       MPLCONFIGDIR=str(output / '.matplotlib'))
    report = {'schema': 'cw-paper-reproduction-v1', 'status': 'running', 'studies': {},
              'python': sys.version}
    receipt = output / 'REPRODUCTION.json'
    receipt.write_text(json.dumps(report, indent=2) + '\n')
    for name in names:
        command = [sys.executable, '-B', str(safe_path(root, studies[name]['script'])),
                   '--output', str(output / name)]
        with (output / f'{name}.log').open('w') as log:
            completed = subprocess.run(command, env=environment, cwd=output, stdout=log,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode != 0:
            report['status'] = 'failed'
            report['studies'][name] = {'status': 'failed', 'returncode': completed.returncode}
            receipt.write_text(json.dumps(report, indent=2) + '\n')
            print((output / f'{name}.log').read_text(errors='replace'), file=sys.stderr, flush=True)
            raise RuntimeError(f'{name} failed; see {output / (name + ".log")}')
        result = output / name / 'REPRODUCTION.json'
        try:
            details = json.loads(result.read_text())
            if details.get('status') not in ('reproduced', 'summary_plot_reproduced',
                                              'saved_score_figure_and_table_reproduced'):
                raise ValueError('Missing successful study status')
        except (OSError, ValueError) as error:
            report['status'] = 'failed'
            report['studies'][name] = {'status': 'failed', 'reason': 'invalid_verification_receipt'}
            receipt.write_text(json.dumps(report, indent=2) + '\n')
            raise RuntimeError(f'{name} did not produce a valid verification receipt') from error
        report['studies'][name] = {'status': 'passed', 'coverage': studies[name]['coverage']}
        receipt.write_text(json.dumps(report, indent=2) + '\n')
        print(f'{name}: passed', flush=True)
    verify(root)
    report['status'] = 'passed'
    receipt.write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    commands.add_parser('verify')
    execution = commands.add_parser('run')
    execution.add_argument('study', help='Study name from list, or all')
    execution.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.command == 'run':
        run(root, args.study, args.output)
    else:
        studies = verify(root)
        if args.command == 'list':
            for name, study in studies.items():
                print(f'{name}: {study["description"]}')
        else:
            print(f'Numerical data verified for {len(studies)} studies.')


if __name__ == '__main__':
    main()
