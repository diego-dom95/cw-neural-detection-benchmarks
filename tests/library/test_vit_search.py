import unittest

import torch

from cwbench.evaluation import CompleteFrequencySearch
from cwbench.inputs import pack_inputs
from cwbench.vit_search import FullBandViT


class ViTSearchTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(57)

    def test_scores_and_gradients_match_full_autograd_scan(self):
        model = FullBandViT(time_bins=4, frequency_bins=4, window_batch_size=2).train()
        inputs = pack_inputs(torch.randn(2, 2, 4, 7, dtype=torch.complex64),
                             torch.ones(2, 2, 4, dtype=torch.bool)).requires_grad_(True)
        parameters = tuple(model.parameters())
        direct = CompleteFrequencySearch(model.local_model, 4, 2)
        expected = direct(inputs)
        expected_gradients = torch.autograd.grad(expected.sum(), (inputs, *parameters))
        actual = model(inputs)
        actual_gradients = torch.autograd.grad(actual.sum(), (inputs, *parameters))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-3, atol=1e-5)

    def test_eval_covers_last_window_and_rejects_short_input(self):
        model = FullBandViT(time_bins=4, frequency_bins=4, window_batch_size=2).eval()
        class Sum(torch.nn.Module):
            def forward(self, inputs):
                return inputs[:, :, 0].sum(dim=(1, 2, 3))
        model.local_model = Sum()
        inputs = torch.zeros(1, 2, 3, 4, 7)
        inputs[:, :, 2] = 1
        inputs[:, :, 0, :, -1] = 2
        with torch.no_grad():
            self.assertEqual(float(model(inputs)), 16.)
            with self.assertRaises(ValueError):
                model(inputs[..., :3])

    def test_local_model_has_no_stochastic_or_batch_dependent_layers(self):
        model = FullBandViT(time_bins=4, frequency_bins=4)
        for module in model.modules():
            self.assertNotIsInstance(module, torch.nn.modules.batchnorm._BatchNorm)
            if isinstance(module, torch.nn.Dropout):
                self.assertEqual(module.p, 0.)
