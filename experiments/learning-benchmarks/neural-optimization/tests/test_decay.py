from notebook_helpers import definitions
import unittest

import src.core
import torch
correction_configs = definitions("optimizers").correction_configs
from src.training import make_optimizer


class DecayTests(unittest.TestCase):
    def test_adamw_decay_is_representable(self):
        torch.set_num_threads(1)
        values = []
        for decay in (0.0001, 0.01):
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1)
            optimizer = make_optimizer(model, {'method': 'AdamW', 'lr': 0.0001, 'weight_decay': decay})
            model.weight.grad = torch.zeros_like(model.weight)
            optimizer.step()
            values.append(model.weight.item())
        self.assertEqual(values[0], 1.0)
        self.assertLess(values[1], 1.0)
        self.assertEqual(values[1], torch.tensor(1 - 0.0001 * 0.01, dtype=torch.float32).item())

    def test_only_optimizer_and_decay_change(self):
        adam = {'method': 'Adam', 'id': 'base', 'lr': 0.0001, 'beta1': 0.9,
                'beta2': 0.999, 'weight_decay': 0.0}
        configs = correction_configs(adam)
        self.assertEqual([c['method'] for c in configs], ['Adam', 'AdamW', 'AdamL2'])
        self.assertEqual([c['weight_decay'] for c in configs], [0.0, 0.01, 0.01])
        for config in configs:
            for key in ('lr', 'beta1', 'beta2'):
                self.assertEqual(config[key], adam[key])


if __name__ == '__main__':
    unittest.main()
