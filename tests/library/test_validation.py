import unittest
from types import SimpleNamespace

import torch

from cwbench.validation import evaluate, wilson_interval


class FakeStream:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(101)
        self.benchmark = SimpleNamespace(false_alarm_probability=0.01)

    def noise_batch(self, count):
        return torch.randn(count, 1, generator=self.generator)

    def signal_batch(self, count, depth):
        return self.noise_batch(count) + 10 / depth


class Score(torch.nn.Module):
    def forward(self, inputs):
        return inputs[:, 0]


class ValidationTest(unittest.TestCase):
    def test_independent_calibration_and_paired_depths_restore_state(self):
        model = Score().train()
        stream = FakeStream()
        before = stream.generator.get_state().clone()
        result, scores = evaluate(model, stream, [1.0, 2.0], calibration_count=1000,
                                  noise_count=1000, signal_count=101, batch_size=16, seed=33)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, stream.generator.get_state()))
        self.assertFalse(torch.equal(scores["calibration"], scores["noise"]))
        torch.testing.assert_close(scores["signals"]["1.0"] - scores["signals"]["2.0"], torch.full((101,), 5.0))
        threshold = result["threshold"]
        self.assertEqual(result["noise"]["exceedances"], int((scores["noise"] > threshold).sum()))
        self.assertEqual(result["signals"]["1.0"]["count"], 101)
        repeated, repeated_scores = evaluate(model, stream, [1.0, 2.0], calibration_count=1000,
                                             noise_count=1000, signal_count=101, batch_size=16, seed=33)
        self.assertEqual(result, repeated)
        torch.testing.assert_close(scores["noise"], repeated_scores["noise"])

    def test_failure_restores_modes_and_rng(self):
        class Broken(Score):
            def forward(self, inputs):
                return inputs[:, 0] * float("nan")
        model, stream = Broken().train(), FakeStream()
        before = stream.generator.get_state().clone()
        with self.assertRaises(RuntimeError):
            evaluate(model, stream, [1.0], calibration_count=10, noise_count=10,
                     signal_count=10, batch_size=2, seed=50)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, stream.generator.get_state()))

    def test_wilson_boundaries(self):
        self.assertAlmostEqual(wilson_interval(0, 100)[0], 0)
        self.assertAlmostEqual(wilson_interval(100, 100)[1], 1)
        interval = wilson_interval(50, 100)
        self.assertAlmostEqual(interval[0], 0.40383153, places=6)
        self.assertAlmostEqual(interval[1], 0.59616847, places=6)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)


if __name__ == "__main__":
    unittest.main()
