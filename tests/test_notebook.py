"""Check the tour's coverage, portable outputs and supplementary sources."""

import ast
import hashlib
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/results_tour.ipynb'


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text())

    def test_cells_are_valid_and_executed(self):
        self.assertEqual(self.notebook['nbformat'], 4)
        identifiers = [cell['id'] for cell in self.notebook['cells']]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertIsInstance(cell['execution_count'], int)
                self.assertFalse(any(output['output_type'] == 'error' for output in cell['outputs']))

    def test_main_figures_have_saved_outputs(self):
        calls = []
        for cell in self.notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            source = ''.join(cell['source'])
            if 'tour.figure(' in source:
                calls.extend(re.findall(r'tour.figure\("([a-z]+)"', source))
                self.assertTrue(any('image/png' in output.get('data', {}) for output in cell['outputs']))
        self.assertEqual(set(calls), {'budget', 'sensitivity', 'training', 'coherent', 'phase',
                                     'carrier', 'spindown', 'profiles', 'gaps', 'adaptation',
                                     'validity', 'sky'})
        self.assertEqual(len(calls), 12)

    def test_local_markdown_links_resolve(self):
        for cell in self.notebook['cells']:
            if cell['cell_type'] == 'markdown':
                source = ''.join(cell['source'])
                for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', source):
                    if '://' not in target and not target.startswith('#'):
                        self.assertTrue((NOTEBOOK.parent / target).exists(), target)

    def test_supplementary_preview_provenance(self):
        index = json.loads((ROOT / 'notebooks/assets/previews.json').read_text())
        self.assertEqual(len(index['figures']), 7)
        for row in index['figures']:
            for key in ('source', 'preview'):
                path = (ROOT / row[key]).resolve()
                self.assertTrue(path.is_relative_to(ROOT))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row[key + '_sha256'])

    def test_html_has_embedded_figures(self):
        html = (ROOT / 'notebooks/results_tour.html').read_text()
        self.assertGreaterEqual(html.count('data:image/png;base64,'), 21)
        self.assertNotRegex(html, r'<script[^>]+src=["\x27]https?://')
        self.assertNotIn(str(ROOT), html)

    def test_presentations_can_be_saved_without_changing_input_integrity(self):
        files = json.loads((ROOT / 'MANIFEST.json').read_text())['files']
        self.assertNotIn('notebooks/results_tour.ipynb', files)
        self.assertNotIn('notebooks/results_tour.html', files)
        for path in ('notebooks/tour.py', 'notebooks/build_tour.py', 'notebooks/assets/previews.json'):
            self.assertIn(path, files)

    def test_default_does_not_run_full_reproduction(self):
        code = '\n'.join(''.join(cell['source']) for cell in self.notebook['cells']
                         if cell['cell_type'] == 'code')
        self.assertIn('REGENERATE_FIGURES = False', code)
        self.assertIn('tour.reproduce() if REGENERATE_FIGURES else None', code)


if __name__ == '__main__':
    unittest.main()
