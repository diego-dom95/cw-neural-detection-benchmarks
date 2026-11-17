"""Check the assembled repository's coverage and exported provenance."""

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('repository_runner', ROOT / 'reproduce.py')
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class RepositoryTests(unittest.TestCase):
    def test_repository_integrity(self):
        self.assertEqual(len(RUNNER.verify(ROOT)), 6)

    def test_coverage_is_explicit(self):
        catalog = json.loads((ROOT / 'studies.json').read_text())
        coverage = json.loads((ROOT / 'docs/COVERAGE.json').read_text())
        rows = {row['label']: row for row in coverage['displays']}
        self.assertEqual(len(rows), len(coverage['displays']))
        covered = {label for study in catalog.values() for label in study['coverage']}
        self.assertEqual(len(covered), 10)
        self.assertEqual(len(rows), 32)
        for name, study in catalog.items():
            for label in study['coverage']:
                self.assertEqual(rows[label]['study'], name)
                self.assertEqual(rows[label]['status'], 'recipe_packaged')

    def test_exported_metadata_hashes(self):
        receipt = json.loads((ROOT / 'PUBLIC_EXPORT.json').read_text())
        self.assertEqual(len(receipt['changes']), 21)
        for row in receipt['changes']:
            path = RUNNER.safe_path(ROOT, row['path'])
            self.assertEqual(RUNNER.digest(path), row['export_sha256'])
            self.assertNotEqual(row['original_sha256'], row['export_sha256'])
            self.assertEqual(path.suffix, '.json')

    def test_no_flagged_text(self):
        audit = json.loads((ROOT / 'release_audit.json').read_text())
        self.assertEqual(audit['status'], 'no_flagged_text')
        self.assertEqual(audit['findings'], [])

    def test_covered_figures_match_manuscript_snapshot(self):
        coverage = json.loads((ROOT / 'docs/COVERAGE.json').read_text())
        for row in coverage['displays']:
            if row['study'] and row['kind'] == 'figure':
                expected = {RUNNER.digest(path) for path in
                            (ROOT / 'studies' / row['study'] / 'expected').glob('*.pdf')}
                for asset in row['assets']:
                    self.assertIn(asset['sha256'], expected, row['label'])


if __name__ == '__main__':
    unittest.main()
