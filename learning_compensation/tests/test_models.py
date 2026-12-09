"""Interface and deterministic inference checks; no optimization/training."""
import unittest
import torch
from learning_compensation.models import make_model


class Models(unittest.TestCase):
    def test_shapes_finite_loss_and_batch_independence(self):
        for kind in ('gru', 'diffusion'):
            config = dict(kind=kind, hidden_dim=8, diffusion_steps=10, sampling_steps=3)
            model = make_model(config, 38).eval()
            x = torch.zeros(2, 5, 38)
            with torch.no_grad():
                prediction = model.predict(x, seed=7)
                self.assertEqual(tuple(prediction.shape), (2, 3))
                self.assertTrue(torch.isfinite(model.loss(x, torch.zeros(2, 3))).item())
                torch.testing.assert_close(prediction[:1], model.predict(x[:1], seed=7))


if __name__ == '__main__':
    unittest.main()
