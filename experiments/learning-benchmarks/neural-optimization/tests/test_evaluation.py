import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import src.core
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from notebook_helpers import definitions
from src.artifacts import write_json
from src.core import classification_metrics


class EvaluationTests(unittest.TestCase):
    def test_fresh_notebook_evaluation_and_cache(self):
        evaluate = definitions('comparison').evaluate_locked
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            data = repo / 'supervised-learning/data/base'
            output = repo / 'neural-optimization/results/final'
            data.mkdir(parents=True)
            output.mkdir(parents=True)
            rng = np.random.default_rng(44)
            columns = [f'x{i}' for i in range(23)]
            development = pd.DataFrame(rng.normal(size=(20, 23)), columns=columns)
            test = pd.DataFrame(rng.normal(size=(4000, 23)), columns=columns,
                                index=pd.RangeIndex(1000, 5000, name='source_row'))
            test['GenHlth'] = np.tile(np.arange(1, 6), 800)
            test.to_csv(data / 'test.csv')
            torch.manual_seed(44)
            model = src.core.make_model()
            torch.save({'state_dict': model.state_dict(), 'hidden': [32, 32],
                        'input_size': 23, 'labels': [1, 2, 3, 4, 5]}, repo / 'model.pt')
            joblib.dump(StandardScaler().fit(development.iloc[:15]), repo / 'preprocessing.joblib')
            np.savez(repo / 'rows.npz', train=np.arange(15), val=np.arange(15, 20))
            config = {'models': [{'part': 'baseline', 'stage': '', 'condition': 'SGD',
                                  'fold': 1, 'seed': 44, 'run': 'reference',
                                  'checkpoint': 'model.pt', 'preprocessing': 'preprocessing.joblib',
                                  'rows': 'rows.npz', 'state_sha256': src.core.state_digest(model)}]}
            write_json(output / 'selection_lock.json', config)
            replacements = {'lock_evaluation': lambda _: config,
                            'load_development': lambda _: (development, None, None)}
            with patch.dict('os.environ', {'OL_REBUILD': '1'}), patch.dict(evaluate.__globals__, replacements):
                metrics, directory = evaluate(repo)
                predictions = pd.read_csv(directory / 'predictions.csv')
                expected = (predictions.actual == predictions.model_000).mean()
                self.assertAlmostEqual(metrics.test_accuracy.iloc[0], expected)
                self.assertEqual(pd.read_csv(directory / 'per_class.csv').support.sum(), 4000)
                self.assertEqual(pd.read_csv(directory / 'confusion.csv')['count'].sum(), 4000)
                with patch.dict(evaluate.__globals__, {'classification_metrics': None}):
                    cached, reused = evaluate(repo)
                self.assertEqual(directory, reused)
                pd.testing.assert_frame_equal(metrics, cached)

    def test_all_classes_and_confusion_orientation(self):
        torch.set_num_threads(1)
        targets = torch.tensor([0, 1, 2, 3, 4, 4])
        prediction = torch.tensor([0, 1, 2, 3, 0, 4])
        logits = torch.nn.functional.one_hot(prediction, 5).float() * 3
        metrics, classes, confusion, saved = classification_metrics(logits, targets)
        self.assertAlmostEqual(metrics['test_accuracy'], 5 / 6)
        self.assertAlmostEqual(metrics['test_balanced_accuracy'], 0.9)
        self.assertAlmostEqual(metrics['test_macro_f1'], (2 / 3 + 3 + 2 / 3) / 5)
        self.assertEqual(confusion[4, 0], 1)
        np.testing.assert_array_equal(classes.support, [1, 1, 1, 1, 2])
        np.testing.assert_array_equal(saved, prediction.numpy() + 1)


if __name__ == '__main__':
    unittest.main()
