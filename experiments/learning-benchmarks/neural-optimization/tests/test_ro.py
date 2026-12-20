from notebook_helpers import definitions
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import load_development
from src.core import prepare_fold
from src.core import make_model
from src.core import state_digest
ValidationObjective = definitions("ro").ValidationObjective
search = definitions("ro").search
make_optimizer = definitions("ro").make_optimizer
pilot_configs = definitions("ro").pilot_configs
import torch


class SearchChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(44)
        self.inputs = torch.randn(17, 23)
        self.targets = torch.arange(17) % 5

    def run_case(self, config):
        torch.manual_seed(45)
        model = make_model()
        optimizer, settings = make_optimizer(config, model, 11044, 100)
        objective = ValidationObjective(model, self.inputs, self.targets, 100)
        steps = []
        search(objective, optimizer, steps)
        self.assertEqual(objective.calls, 100)
        self.assertEqual(optimizer.function_evals, 100)
        self.assertTrue(all(a["best_loss"] >= b["best_loss"]
                            for a, b in zip(objective.trace, objective.trace[1:])))
        with torch.no_grad():
            loss = torch.nn.functional.cross_entropy(model(self.inputs), self.targets).item()
        self.assertEqual(loss, objective.best_loss)
        objective.check_frozen()
        return model, optimizer, objective, steps, settings

    def test_replay_and_best_state(self):
        for method in ["RHC", "SA", "GA"]:
            with self.subTest(method=method):
                config = next(c for c in pilot_configs() if c["method"] == method)
                first = self.run_case(config)
                second = self.run_case(config)
                self.assertEqual(state_digest(first[0]), state_digest(second[0]))
                self.assertEqual([r["candidate_loss"] for r in first[2].trace],
                                 [r["candidate_loss"] for r in second[2].trace])

    def test_restarts(self):
        config = next(c for c in pilot_configs() if c["method"] == "RHC" and c["restarts"] == 2)
        self.assertEqual(self.run_case(config)[1].completed_restarts, 2)

    def test_temperature(self):
        config = next(c for c in pilot_configs() if c["method"] == "SA")
        _, optimizer, _, _, settings = self.run_case(config)
        self.assertAlmostEqual(optimizer.temperature, settings["min_temperature"], places=12)

    def test_ga_evaluation_batches(self):
        for population in (20, 40):
            config = next(c for c in pilot_configs()
                          if c["method"] == "GA" and c["population_size"] == population)
            _, _, _, steps, _ = self.run_case(config)
            self.assertEqual(steps[0]["function_evals"], population)
            self.assertTrue(all(b["function_evals"] - a["function_evals"] == population // 2
                                for a, b in zip(steps, steps[1:])))
            with self.assertRaises(ValueError):
                make_optimizer(config, make_model(), 44, 101)

    def test_objective_budget(self):
        objective = ValidationObjective(make_model(), self.inputs, self.targets, 1)
        loss = objective()
        self.assertFalse(loss.requires_grad)
        with self.assertRaises(RuntimeError):
            objective()
        self.assertEqual(objective.calls, 1)

    def test_preprocessing_excludes_validation(self):
        repo = Path(__file__).resolve().parents[2]
        X, y, folds = load_development(repo / "supervised-learning")
        original = prepare_fold(X, y, folds, 1)
        altered = X.copy()
        altered.loc[folds == 1, "BMI"] += 1000
        changed = prepare_fold(altered, y, folds, 1)
        torch.testing.assert_close(original["train_X"], changed["train_X"], rtol=0, atol=0)
        self.assertFalse(torch.equal(original["val_X"], changed["val_X"]))


if __name__ == "__main__":
    unittest.main()
