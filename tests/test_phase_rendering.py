"""Bound rendering differences without relaxing scientific numerical checks."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('phase_recipe', ROOT / 'studies/phase_spin/reproduce.py')
PHASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PHASE)


class PhaseRenderingTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.ones((979, 752, 4), dtype=np.float32)

    def test_identical_pixels(self):
        report = PHASE.compare_rendering(self.reference, self.reference, strict=True)
        self.assertTrue(report['pixels_identical'])
        self.assertEqual(report['changed_channel_values'], 0)

    def test_sparse_ci_sized_difference_is_reported(self):
        reference = np.ones((1843072,), dtype=np.float32)
        actual = reference.copy()
        actual[:30] -= .92156863
        report = PHASE.compare_rendering(reference, actual)
        self.assertFalse(report['pixels_identical'])
        self.assertEqual(report['changed_channel_values'], 30)
        with self.assertRaises(AssertionError):
            PHASE.compare_rendering(reference, actual, strict=True)

    def test_changed_curve_is_rejected(self):
        actual = self.reference.copy()
        actual[500, 100:600, :3] = 0
        with self.assertRaises(AssertionError):
            PHASE.compare_rendering(self.reference, actual)

    def test_widespread_small_difference_is_rejected(self):
        actual = self.reference - 1 / 255
        with self.assertRaises(AssertionError):
            PHASE.compare_rendering(self.reference, actual)

    def test_mean_error_limit_is_enforced(self):
        actual = self.reference.copy()
        actual.ravel()[:100] = 0
        with self.assertRaises(AssertionError):
            PHASE.compare_rendering(self.reference, actual)

    def test_shape_change_is_rejected(self):
        with self.assertRaises(AssertionError):
            PHASE.compare_rendering(self.reference, self.reference[:1])

    def test_invalid_values_are_rejected(self):
        for value in (np.nan, np.inf, -1, 2):
            with self.subTest(value=value):
                actual = self.reference.copy()
                actual[0, 0, 0] = value
                with self.assertRaises(AssertionError):
                    PHASE.compare_rendering(self.reference, actual)


if __name__ == '__main__':
    unittest.main()
