import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from calibrated_transformer import AdaptiveTemperature, CalibratedTransformer, GlobalTemperature
from study import INPUT, arrays, fit_global, load_observations, metrics, nll_interval, probabilities


class MockDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor([0., 1., 2., 3., 4.]))

    def forward(self, input_ids, attention_mask, logits_to_keep):
        return SimpleNamespace(logits=self.bias.expand(len(input_ids), 1, -1))


class CalibrationTests(unittest.TestCase):
    def test_adaptive_head_preserves_permutation_and_common_logit_shift(self):
        torch.manual_seed(7)
        head = AdaptiveTemperature(0.)
        with torch.no_grad():
            head.network[-1].weight.fill_(0.2)
        logits = torch.tensor([[2., 0., -1., 1.], [0., 4., 1., -2.]])
        permutation = torch.tensor([2, 0, 3, 1])
        self.assertTrue(torch.allclose(head(logits), head(logits[:, permutation] + 15.)))
        probs = (logits / head(logits)[:, None]).softmax(dim=1)
        self.assertTrue(torch.equal(probs.argmax(dim=1), logits.argmax(dim=1)))
        self.assertTrue(torch.all(head(logits) > 0))

    def test_wrapper_freezes_decoder_and_rejects_right_padding(self):
        base = MockDecoder()
        model = CalibratedTransformer(base, [1, 2, 3, 4], GlobalTemperature().double())
        model.train()
        self.assertFalse(base.training)
        self.assertFalse(base.bias.requires_grad)
        output = model(torch.tensor([[1, 2], [0, 3]]), torch.tensor([[1, 1], [0, 1]]))
        self.assertTrue(torch.allclose(output["probabilities"].sum(dim=-1), torch.ones(2, dtype=torch.float64)))
        self.assertTrue(torch.equal(output["logits"].argmax(dim=-1), output["probabilities"].argmax(dim=-1)))
        with self.assertRaises(ValueError):
            model(torch.tensor([[1, 0]]), torch.tensor([[1, 0]]))

    def test_fitting_global_temperature_improves_calibration_nll_on_fit_data(self):
        logits = torch.tensor([[5., 0., 0., 0.]] * 8, dtype=torch.float64)
        targets = torch.tensor([0, 0, 0, 0, 1, 1, 2, 3])
        raw = metrics(probabilities(logits, None), targets.numpy())["nll"]
        head = fit_global(logits, targets)
        fitted = metrics(probabilities(logits, head), targets.numpy())["nll"]
        self.assertLess(fitted, raw)
        self.assertGreater(float(head(logits)[0].detach()), 1.)

    def test_recorded_split_integrity(self):
        val, test = load_observations(INPUT)
        x, y = arrays(val)
        self.assertEqual(x.shape, (128, 4))
        self.assertEqual(len(y), 128)
        self.assertTrue(all(len(rows) == 256 for rows in test.values()))
        self.assertTrue(np.isfinite(x.numpy()).all())

    def test_paired_nll_interval_is_zero_for_identical_probabilities(self):
        probs = np.array([[.7, .1, .1, .1], [.2, .3, .4, .1]])
        self.assertEqual(nll_interval(probs, probs, np.array([0, 2])), [0., 0.])


if __name__ == "__main__":
    unittest.main()
