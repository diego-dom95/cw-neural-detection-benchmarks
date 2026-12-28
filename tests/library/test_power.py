import unittest
from types import SimpleNamespace

import torch

from cwbench import BandPower, TrackPower, pack_inputs


class PowerTests(unittest.TestCase):
    def test_drift_gaps_and_first_winner(self):
        bins = torch.tensor([[[1, 1], [1, 1]], [[1, 14], [2, 13]], [[1, 14], [2, 13]]])
        valid = torch.ones(2, 2, 2, dtype=torch.bool)
        valid[0, 1, 0] = False
        sfts = torch.zeros(2, 2, 2, 16, dtype=torch.complex64)
        sfts[0, 0, 0, 1] = 3 + 4j
        sfts[0, 0, 1, 14] = 2j
        sfts[0, 1, 1, 13] = 1
        sfts[0, 1, 0, 2] = 100
        sfts[1, :, :, 1] = 2
        inputs = pack_inputs(sfts, valid)
        torch.testing.assert_close(BandPower()(inputs), torch.tensor([25., 16.]))
        for size in (1, 2, 4):
            search = TrackPower(bins, 16, chunk_size=size)
            scores, winners = search.best_track(inputs)
            torch.testing.assert_close(scores, torch.tensor([30., 16.]))
            self.assertEqual(winners.tolist(), [1, 0])
            torch.testing.assert_close(search(inputs), scores)

    def test_width_and_geometry(self):
        bins = torch.tensor([[[1], [2]]], dtype=torch.int32)
        inputs = pack_inputs(torch.ones(1, 2, 1, 4, dtype=torch.complex64),
                             torch.ones(1, 2, 1, dtype=torch.bool))
        self.assertEqual(TrackPower(bins, 4, width=3)(inputs).item(), 6)
        for invalid in (bins - 1, bins + 1, bins.float()):
            with self.assertRaises(ValueError):
                TrackPower(invalid, 4, width=3)
        with self.assertRaises(ValueError):
            TrackPower(bins, 5)(inputs)

    def test_grid_uses_both_detector_velocities_and_reference_epoch(self):
        def response(name, alpha, delta):
            delay = torch.zeros(len(alpha), 2, dtype=alpha.dtype)
            rate = torch.ones_like(delay)
            if name == "L1":
                rate += 0.01
            return delay, rate

        simulator = SimpleNamespace(device="cpu", config=SimpleNamespace(detectors=("H1", "L1")),
                                    time_offsets=torch.tensor([0., 1., 2., 3.]),
                                    sft_midpoint_indices=[1, 3], reference_offset=2.,
                                    barycentric_response_at_sfts=response)
        benchmark = SimpleNamespace(tsft=1., time_bins=2, frequency_bins=16,
                                    reference_frequency=100., source_bandwidth=1.,
                                    minimum_spindown=-1., maximum_spindown=0.,
                                    manifest=lambda: {"first_bin_center_hz": 95.})
        stream = SimpleNamespace(benchmark=benchmark, simulator=simulator)
        bank = TrackPower.from_stream(stream, sky_points=2, chunk_size=4)
        self.assertEqual(bank.coordinates.shape, (18, 4))
        self.assertEqual(bank.bins[0].tolist(), [[6, 4], [7, 5]])
        self.assertEqual(bank.bins[-1].tolist(), [[6, 6], [7, 7]])
        self.assertEqual(bank.coordinates[-1, 2:].tolist(), [101., 0.])
