from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.core  # Match the notebook's numeric library load order.
from src.training import AdamNoBias
import torch


class AdamChecks(unittest.TestCase):
    def test_corrected_matches_torch(self):
        for decay in (0.0, 0.01):
            p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.0], dtype=torch.float64))
            q = torch.nn.Parameter(p.detach().clone())
            custom = AdamNoBias([p], lr=0.01, betas=(0.8, 0.95), weight_decay=decay,
                                bias_correction=True)
            reference = torch.optim.Adam([q], lr=0.01, betas=(0.8, 0.95), weight_decay=decay)
            for step in range(1, 6):
                gradient = torch.tensor([step / 10, -0.2, 0.0], dtype=torch.float64)
                p.grad, q.grad = gradient.clone(), gradient.clone()
                custom.step()
                reference.step()
                torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)

    def test_uncorrected_update(self):
        p = torch.nn.Parameter(torch.tensor([1.0, -1.0], dtype=torch.float64))
        optimizer = AdamNoBias([p], lr=0.01, betas=(0.9, 0.99))
        mean, square = np.zeros(2), np.zeros(2)
        expected = np.array([1.0, -1.0])
        for gradient in [np.array([0.2, -0.4]), np.array([-0.1, 0.3])]:
            mean = 0.9 * mean + 0.1 * gradient
            square = 0.99 * square + 0.01 * gradient ** 2
            expected -= 0.01 * mean / (np.sqrt(square) + 1e-8)
            p.grad = torch.from_numpy(gradient.copy())
            optimizer.step()
            np.testing.assert_allclose(p.detach().numpy(), expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
