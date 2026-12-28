import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from cwbench import BandPower, DualDetectorCNN, calibrate_threshold, count_exceedances, pack_inputs
from cwbench.training import fit


class Stream:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(5)
        self.benchmark = SimpleNamespace(false_alarm_probability=0.01)
        self.depths = []

    def noise_batch(self, count):
        return torch.zeros(count, 2)

    def signal_batch(self, count, depth):
        return torch.ones(count, 2) / depth

    def batch(self, count, depth):
        self.depths.append(depth)
        return self.noise_batch(count), torch.zeros(count)


class PipelineTests(unittest.TestCase):
    def test_readout_and_mask(self):
        torch.set_num_threads(2)
        valid = torch.ones(1, 2, 32, dtype=torch.bool)
        valid[0, 1, 0] = False
        sfts = torch.zeros(1, 2, 32, 512, dtype=torch.complex64)
        sfts[0, 1, 0, 0] = 100
        sfts[0, 0, -1, -1] = 3 + 4j
        inputs = pack_inputs(sfts, valid)
        self.assertEqual(BandPower()(inputs).item(), 25)
        model = DualDetectorCNN(readout="frequency_max").eval()
        with torch.no_grad():
            scores = model.frequency_scores(inputs)
            self.assertEqual(scores.shape, (1, 16))
            torch.testing.assert_close(model(inputs), scores.amax(-1))

    def test_strict_threshold(self):
        threshold = calibrate_threshold(torch.arange(200.))
        self.assertEqual(threshold, 198)
        self.assertEqual(count_exceedances(torch.tensor([198., 199.]), threshold)["exceedances"], 1)

    def test_training_cycle_and_earliest_tie(self):
        stream = Stream()
        model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Flatten(0))
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder)/"model.pt"
            options = dict(steps=8, batch_size=2, validation_interval=4, validation_seed=101,
                           calibration_count=8, noise_count=4, signal_count=2, checkpoint=checkpoint)
            result = fit(model, stream, **options)
            self.assertEqual(stream.depths, [3., 5., 8., 11.] * 2)
            self.assertEqual(result["selected_step"], 4)
            self.assertFalse(model.training)
            saved = torch.load(checkpoint, weights_only=True)
            torch.testing.assert_close(saved["model_state_dict"], model.state_dict())
            with self.assertRaises(FileExistsError):
                fit(model, stream, **options)
            with self.assertRaises(ValueError):
                fit(model, stream, **dict(options, validation_seed=4))
