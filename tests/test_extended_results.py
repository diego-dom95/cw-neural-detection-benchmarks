"""Numerical and output-safety checks for the added saved-result recipe."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('extended', ROOT / 'studies/extended_results/reproduce.py')
EXTENDED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXTENDED)


class ExtendedResultsTests(unittest.TestCase):
    def test_counts_for_all_carriers_and_gaps(self):
        paths = list((EXTENDED.INPUTS / 'gaps').glob('*.json'))
        paths += [EXTENDED.INPUTS / f'transfer/{carrier}.json' for carrier in (20, 60, 100, 200, 500, 740)]
        for path in paths:
            EXTENDED.check_points(json.loads(path.read_text()))

    def test_inconsistent_counts_rejected(self):
        with self.assertRaises(ValueError):
            EXTENDED.check_points({'metrics': [{'analysis': 'independent_calibration',
                'count': 10, 'exceedances': 3, 'fraction': .4}]})

    def test_zero_count_rejected(self):
        with self.assertRaises(ValueError):
            EXTENDED.check_points({'metrics': [{'analysis': 'independent_calibration',
                'count': 0, 'exceedances': 0, 'fraction': 0}]})

    def test_output_existing_or_inside_repository_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                EXTENDED.reproduce(Path(directory))
        with self.assertRaises(ValueError):
            EXTENDED.reproduce(ROOT / 'do-not-create-results')

    def test_paper_cost_values_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            EXTENDED.cost(output)
            with (output / 'table_III_cost.csv').open(newline='') as handle:
                rows = {row['method']: row for row in csv.DictReader(handle)}
            self.assertEqual(len(rows), 6)
            self.assertAlmostEqual(float(rows['Blind WEAVE']['inference_seconds']) / 60, 39.1, places=1)
            self.assertAlmostEqual(1000 * float(rows['ViT-BASE']['inference_seconds']), 181, delta=.5)
            self.assertAlmostEqual(1000 * float(rows['ResNet-50, frequency max']['inference_seconds']), 9.13, places=2)
            self.assertEqual(rows['ResNet-50, global mean']['inference_seconds'], '')
            self.assertEqual(rows['ViT-BASE']['selected_examples'], '1000000')

    def test_empty_export_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                EXTENDED.write_csv(Path(directory) / 'empty.csv', [])

    def test_validation_records_and_reported_residuals(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            EXTENDED.validation(output)
            with (output / 'demod_validation.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 120)
            self.assertAlmostEqual(max(abs(float(row['scaled_residual'])) for row in rows), .000141923, delta=1e-9)
            with (output / 'generation_validation.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row['cases'], '12')
                self.assertEqual(row['detector_network_comparisons'], '36')
                self.assertLess(float(row['maximum_unfitted_relative_l2']), 2.12e-6)


if __name__ == '__main__':
    unittest.main()
