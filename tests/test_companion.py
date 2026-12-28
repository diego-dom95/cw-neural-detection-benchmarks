"""Offline integrity, safe-output and subprocess-failure tests."""

import importlib.util
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('companion_runner', ROOT / 'reproduce.py')
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class CompanionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'bundle'
        self.root.mkdir()
        self.output = self.root.parent / 'results'

    def manifest(self, script='raise SystemExit(2)\n'):
        files = {'reproduce.py': '', 'studies.json': json.dumps({
            'example': {'script': 'studies/example/reproduce.py', 'coverage': []}}),
            'studies/example/inputs/scores.csv': 'score\n0.5\n',
            'studies/example/inputs/summary.json': '{"count": 1}',
            'studies/example/reproduce.py': script}
        manifest = {'schema': 'cw-numerical-data-v1', 'files': {}}
        for name, content in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
            if '/inputs/' in name:
                manifest['files'][name] = {'bytes': path.stat().st_size, 'sha256': RUNNER.digest(path)}
        self.write_manifest(manifest)
        return manifest

    def write_manifest(self, manifest):
        (self.root / 'MANIFEST.json').write_text(json.dumps(manifest))

    def test_valid_and_tampered_bundle(self):
        self.manifest()
        self.assertEqual(list(RUNNER.verify(self.root)), ['example'])
        (self.root / 'studies/example/inputs/scores.csv').write_text('score\n0.6\n')
        with self.assertRaisesRegex(ValueError, 'scores.csv'):
            RUNNER.verify(self.root)
        with self.assertRaisesRegex(ValueError, 'scores.csv'):
            RUNNER.verify_data(self.root, 'example')

    def test_edits_outside_datasets(self):
        self.manifest()
        for name in ('README.md', 'reproduce.py', 'studies/example/reproduce.py',
                     'studies/example/inputs/plot.png', 'studies/example/inputs/config.json'):
            (self.root / name).write_text('changed')
        self.assertEqual(list(RUNNER.verify(self.root)), ['example'])

    def test_study_script_must_stay_in_its_folder(self):
        self.manifest()
        catalog = {'example': {'script': 'reproduce.py', 'coverage': []}}
        (self.root / 'studies.json').write_text(json.dumps(catalog))
        with self.assertRaisesRegex(ValueError, 'Invalid study entry point'):
            RUNNER.verify(self.root)

    def test_missing_required_manifest_entry(self):
        manifest = self.manifest()
        del manifest['files']['studies/example/inputs/scores.csv']
        self.write_manifest(manifest)
        with self.assertRaises(ValueError):
            RUNNER.verify(self.root)

    def test_absolute_and_parent_paths_rejected(self):
        for name in ('../outside', '/tmp/outside', '.', 'data/../../outside'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                RUNNER.safe_path(self.root, name)

    def test_symlink_escape_rejected(self):
        (self.root / 'escape').symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            RUNNER.safe_path(self.root, 'escape/secret')

    def test_output_overlap_rejected(self):
        for output in (self.root, self.root / 'new', self.root.parent):
            with self.subTest(output=output), self.assertRaises(ValueError):
                RUNNER.run(self.root, 'all', output)

    def test_unknown_study_does_not_create_output(self):
        self.manifest()
        with self.assertRaises(ValueError):
            RUNNER.run(self.root, 'unknown', self.output)
        self.assertFalse(self.output.exists())

    def test_failure_is_recorded(self):
        self.manifest('print("underlying study error", flush=True)\nraise SystemExit(2)\n')
        console = io.StringIO()
        with contextlib.redirect_stderr(console), self.assertRaises(RuntimeError):
            RUNNER.run(self.root, 'all', self.output)
        self.assertIn('underlying study error', console.getvalue())
        record = json.loads((self.output / 'REPRODUCTION.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['studies']['example']['returncode'], 2)

    def test_success_and_no_overwrite(self):
        self.manifest('import json, pathlib, sys\n'
                      'output = pathlib.Path(sys.argv[-1])\n'
                      'output.mkdir()\n'
                      '(output / "REPRODUCTION.json").write_text(json.dumps({"status": "reproduced"}))\n')
        RUNNER.run(self.root, 'all', self.output)
        record = json.loads((self.output / 'REPRODUCTION.json').read_text())
        self.assertEqual(record['status'], 'passed')
        with self.assertRaises(ValueError):
            RUNNER.run(self.root, 'all', self.output)

    def test_missing_receipt_is_a_recorded_failure(self):
        self.manifest('pass\n')
        with self.assertRaises(RuntimeError):
            RUNNER.run(self.root, 'all', self.output)
        record = json.loads((self.output / 'REPRODUCTION.json').read_text())
        self.assertEqual(record['status'], 'failed')

    def test_failed_receipt_is_rejected(self):
        self.manifest('import json, pathlib, sys\n'
                      'output = pathlib.Path(sys.argv[-1])\n'
                      'output.mkdir()\n'
                      '(output / "REPRODUCTION.json").write_text(json.dumps({"status": "failed"}))\n')
        with self.assertRaises(RuntimeError):
            RUNNER.run(self.root, 'all', self.output)
        record = json.loads((self.output / 'REPRODUCTION.json').read_text())
        self.assertEqual(record['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
