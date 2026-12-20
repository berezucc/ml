from notebook_helpers import definitions
import unittest

import src.core
import pandas as pd
pair_with_reference = definitions("regularization").pair_with_reference


class PairingTests(unittest.TestCase):
    def test_pair_by_fold_and_seed(self):
        table = pd.DataFrame({'fold': [1, 2, 1], 'seed': [45, 44, 44], 'loss': [1.1, 1.3, 1.2]})
        reference = pd.DataFrame({'fold': [1, 1, 2], 'seed': [44, 45, 44], 'loss': [1.0, 0.8, 1.1]})
        result = pair_with_reference(table, reference, ['loss'])
        self.assertEqual(list(result.seed), [45, 44, 44])
        for actual, expected in zip(result.loss_change, [0.3, 0.2, 0.2]):
            self.assertAlmostEqual(actual, expected)

    def test_missing_or_duplicate_reference_fails(self):
        table = pd.DataFrame({'fold': [1], 'seed': [44], 'loss': [1.0]})
        missing = pd.DataFrame({'fold': [1], 'seed': [45], 'loss': [1.0]})
        with self.assertRaises(ValueError):
            pair_with_reference(table, missing, ['loss'])
        duplicate = pd.concat([table, table])
        with self.assertRaises(pd.errors.MergeError):
            pair_with_reference(table, duplicate, ['loss'])


if __name__ == '__main__':
    unittest.main()
