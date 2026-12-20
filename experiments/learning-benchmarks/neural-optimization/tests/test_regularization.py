from notebook_helpers import definitions
import unittest

import src.core
import torch
from src.training import train_gradient
from src.core import make_model
from src.core import state_digest
regularization_configs = definitions("regularization").regularization_configs


class RegularizationTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.data = {f'{split}_X': torch.randn(40, 23, generator=rng) for split in ('train', 'val')}
        self.data.update({f'{split}_y': torch.arange(40) % 5 for split in ('train', 'val')})
        self.adam = {'id': 'Adam', 'method': 'Adam', 'lr': 0.0001,
                     'beta1': 0.9, 'beta2': 0.999, 'weight_decay': 0.0}

    def test_dropout_noise_and_smoothing(self):
        original = {key: value.clone() for key, value in self.data.items()}
        config = {**self.adam, 'dropout': 0.2, 'input_noise': 0.05, 'label_smoothing': 0.05}
        first, history, summary = train_gradient(self.data, config, 44, epochs=2, batch_size=16)
        second, _, repeat = train_gradient(self.data, config, 44, epochs=2, batch_size=16)
        self.assertEqual(state_digest(first), state_digest(second))
        self.assertEqual(summary['gradient_evals'], 6)
        self.assertEqual(summary['initial_state_sha256'], repeat['initial_state_sha256'])
        for key in original:
            torch.testing.assert_close(self.data[key], original[key], rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(first(self.data['val_X']), first(self.data['val_X']), rtol=0, atol=0)
        plain = make_model(23)
        plain.load_state_dict(first.state_dict())
        plain.eval()
        with torch.no_grad():
            torch.testing.assert_close(first(self.data['val_X']), plain(self.data['val_X']), rtol=0, atol=0)
        self.assertEqual(list(history.epoch), [0, 1, 2])

    def test_early_stop_restores_initial_best(self):
        config = {**self.adam, 'lr': 0.0, 'patience': 1}
        model, history, summary = train_gradient(self.data, config, 44, epochs=10, batch_size=16)
        self.assertEqual(summary['epochs_run'], 1)
        self.assertEqual(summary['gradient_evals'], 3)
        self.assertEqual(summary['best_epoch'], 0)
        self.assertTrue(summary['restored_best'])
        self.assertEqual(summary['initial_state_sha256'], state_digest(model))
        self.assertEqual(summary['val_loss'], history.iloc[0].val_loss)

    def test_fixed_adam_sweep(self):
        configs = regularization_configs(self.adam)
        self.assertEqual(len(configs), 16)
        for config in configs:
            for key in ('method', 'lr', 'beta1', 'beta2'):
                self.assertEqual(config[key], self.adam[key])


if __name__ == '__main__':
    unittest.main()
