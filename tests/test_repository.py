"""Check the assembled repository's coverage and exported provenance."""

import importlib.util
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('repository_runner', ROOT / 'reproduce.py')
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class RepositoryTests(unittest.TestCase):
    def test_repository_integrity(self):
        self.assertEqual(len(RUNNER.verify(ROOT)), 7)

    def test_coverage_is_explicit(self):
        catalog = json.loads((ROOT / 'studies.json').read_text())
        coverage = json.loads((ROOT / 'docs/COVERAGE.json').read_text())
        rows = {row['label']: row for row in coverage['displays']}
        self.assertEqual(len(rows), len(coverage['displays']))
        covered = {label for study in catalog.values() for label in study['coverage']}
        self.assertEqual(len(covered), 14)
        self.assertEqual(len(rows), 15)
        for name, study in catalog.items():
            for label in study['coverage']:
                self.assertEqual(rows[label]['study'], name)
                self.assertEqual(rows[label]['status'], 'recipe_packaged')

    def test_exported_metadata_paths(self):
        receipt = json.loads((ROOT / 'PUBLIC_EXPORT.json').read_text())
        self.assertEqual(len(receipt['changes']), 21)
        for row in receipt['changes']:
            path = RUNNER.safe_path(ROOT, row['path'])
            self.assertTrue(path.is_file())
            self.assertEqual(path.suffix, '.json')

    def test_no_flagged_text(self):
        audit = json.loads((ROOT / 'release_audit.json').read_text())
        self.assertEqual(audit['status'], 'no_flagged_text')
        self.assertEqual(audit['findings'], [])

    def test_covered_figures_are_present(self):
        coverage = json.loads((ROOT / 'docs/COVERAGE.json').read_text())
        for row in coverage['displays']:
            if row['study'] and row['kind'] == 'figure':
                expected = ROOT / 'studies' / row['study'] / 'expected'
                self.assertTrue(row['assets'])
                for asset in row['assets']:
                    path = RUNNER.safe_path(expected, asset.get('reference', asset['filename']))
                    self.assertTrue(path.is_file(), row['label'])

    def test_review_export_integrity(self):
        bundle = ROOT / 'studies/extended_results'
        export = json.loads((bundle / 'EXPORT.json').read_text())
        for name, row in export['files'].items():
            self.assertTrue(RUNNER.safe_path(bundle, name).is_file())
            self.assertFalse(Path(row['source']).is_absolute())
            self.assertNotIn('..', Path(row['source']).parts)
            self.assertTrue(row['transformation'])

    def test_manifest_covers_only_numerical_data(self):
        files = json.loads((ROOT / 'MANIFEST.json').read_text())['files']
        for name in files:
            path = Path(name)
            self.assertEqual(path.parts[0], 'studies')
            self.assertIn(path.parts[2], {'inputs', 'expected'})
            self.assertIn(path.suffix, {'.csv', '.npz', '.pt', '.json'})
        for name in ('studies/gap_encoding/inputs/manifest.json',
                     'studies/observed_gaps/inputs/production/geometry-0/scores.pt',
                     'studies/phase_spin/expected/reported_numbers.json'):
            self.assertIn(name, files)

    def test_updated_snapshot_and_supporting_results(self):
        coverage = json.loads((ROOT / 'docs/COVERAGE.json').read_text())
        self.assertEqual(coverage['snapshot']['id'], 'author-supervisor-revision-20261127')
        self.assertIsNone(coverage['snapshot']['git_commit'])
        self.assertEqual(sum(row['kind'] == 'figure' for row in coverage['displays']), 12)
        catalog = json.loads((ROOT / 'studies.json').read_text())
        self.assertEqual(catalog['observed_gaps']['coverage'], [])
        self.assertIn('observed_schedule_curves', catalog['observed_gaps']['supporting_coverage'])

    def test_reader_links_resolve(self):
        documents = [ROOT / 'README.md', *(ROOT / 'docs').glob('*.md'),
                     ROOT / 'studies/extended_results/README.md']
        for document in documents:
            for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', document.read_text()):
                if '://' not in target and not target.startswith('#'):
                    self.assertTrue((document.parent / target.split('#')[0]).exists(),
                                    f'{document.relative_to(ROOT)}: {target}')


if __name__ == '__main__':
    unittest.main()
