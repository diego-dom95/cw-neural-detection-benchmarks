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


def verify(root):
    manifest = json.loads((root / 'MANIFEST.json').read_text())
    if manifest.get('schema') != 'cw-paper-companion-v1' or not manifest.get('files'):
        raise ValueError('Missing or unsupported release manifest')
    required = {'reproduce.py', 'studies.json', 'docs/COVERAGE.json', 'docs/COVERAGE.md'}
    if not required <= manifest['files'].keys():
        raise ValueError('Incomplete release manifest')
    for name, entry in manifest['files'].items():
        path = safe_path(root, name)
        if not path.is_file() or path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
            raise ValueError(f'File integrity check failed: {name}')
    studies = json.loads((root / 'studies.json').read_text())
    for name, study in studies.items():
        script = safe_path(root, study['script'])
        if str(script.relative_to(root)) not in manifest['files']:
            raise ValueError(f'Unverified study entry point: {name}')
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
              'bundle_manifest_sha256': digest(root / 'MANIFEST.json'), 'python': sys.version}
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
        report['studies'][name] = {'status': 'passed', 'receipt_sha256': digest(result),
                                  'coverage': studies[name]['coverage']}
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
            print(f'Integrity checks passed for {len(studies)} studies.')


if __name__ == '__main__':
    main()
