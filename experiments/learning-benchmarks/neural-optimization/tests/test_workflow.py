from notebook_helpers import definitions
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from reproduce import prepare_workspace
from src.artifacts import code_hash, complete_run, run_directory, save_lock
lock_selection = definitions("ro").lock_selection
current_results = definitions("comparison").load_current_results
audit_regularization = definitions("regularization").audit_regularization


REPO = Path(__file__).resolve().parents[2]


class WorkflowTests(unittest.TestCase):
    def test_saved_run_keeps_provenance_and_rejects_changed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'candidate': {'lr': 0.01}, 'code_sha256': 'old', 'environment': {'version': 1}}
            with patch.dict('os.environ', {'OL_REBUILD': '1'}):
                run, reused = run_directory(root, 'fit', config)
                self.assertFalse(reused)
                (run / 'model.txt').write_text('saved weights')
                complete_run(run, ['model.txt'])
                lock = root / 'selection.json'
                save_lock(lock, config)
            original = (run / 'config.json').read_bytes()
            (root / 'summary.csv').write_text('condition,loss\nAdam,1.0\n')
            (root / 'active.json').write_text(json.dumps({'directory': run.name}))
            changed_source = {**config, 'code_sha256': 'new', 'environment': {'version': 2}}
            with patch.dict('os.environ', {'OL_REBUILD': '0'}):
                self.assertEqual(run_directory(root, 'fit', changed_source), (run, True))
                self.assertEqual(save_lock(lock, changed_source), config)
                self.assertEqual((run / 'config.json').read_bytes(), original)
                with self.assertRaises(ValueError):
                    run_directory(root, 'fit', {**changed_source, 'candidate': {'lr': 0.1}})
                with self.assertRaises(ValueError):
                    save_lock(lock, {**changed_source, 'candidate': {'lr': 0.1}})
                (run / 'model.txt').write_text('changed weights')
                with self.assertRaisesRegex(ValueError, 'Artifact changed'):
                    run_directory(root, 'fit', changed_source)

    def test_code_hash_tracks_notebook_code_and_shared_helpers(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            root = repo / 'neural-optimization'
            (root / 'src').mkdir(parents=True)
            helper = root / 'src/core.py'
            helper.write_text('value = 1\n')
            notebook = root / 'ro.ipynb'
            cells = [{'cell_type': 'code', 'source': ['value = 1'], 'outputs': []}]
            notebook.write_text(json.dumps({'cells': cells}))
            original = code_hash(repo, notebook.name)
            cells[0]['outputs'] = [{'text': 'saved result'}]
            notebook.write_text(json.dumps({'cells': cells}))
            self.assertEqual(code_hash(repo, notebook.name), original)
            cells[0]['source'] = ['value = 2']
            notebook.write_text(json.dumps({'cells': cells}))
            changed = code_hash(repo, notebook.name)
            self.assertNotEqual(changed, original)
            helper.write_text('value = 2\n')
            self.assertNotEqual(code_hash(repo, notebook.name), changed)

    def test_regularization_audit_without_optional_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            root = repo / "neural-optimization/results/regularization"
            root.mkdir(parents=True)
            original = REPO / "neural-optimization/results/regularization"
            for name in ("selected.json", "screening", "confirmation", "combinations", "main"):
                (root / name).symlink_to(original / name)
            (root.parent / "optimizers").symlink_to(REPO / "neural-optimization/results/optimizers")
            checks = audit_regularization(repo)
            self.assertTrue(checks.fixed_adam.all())
            self.assertEqual(set(checks.stage), {"screening", "confirmation", "combinations", "main"})

    def test_ro_selection_bootstraps_and_preserves_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for stage in ("screening", "confirmation"):
                (root / stage).mkdir()
                (root / stage / "summary.csv").write_text("config_id,val_loss\na,1.1\n")
            configs = [{"id": "a", "method": "RHC"}]
            selection = lock_selection(root, configs)
            self.assertEqual(selection["budget"], 10000)
            path = root / "selected.json"
            original = path.read_bytes()
            self.assertEqual(lock_selection(root, configs), selection)
            self.assertEqual(path.read_bytes(), original)
            (root / "confirmation/summary.csv").write_text("config_id,val_loss\na,1.0\n")
            with self.assertRaisesRegex(ValueError, "new reproduction workspace"):
                lock_selection(root, configs)
            self.assertEqual(path.read_bytes(), original)

    def test_workspace_has_no_historical_results(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "neural-optimization"
            source.mkdir()
            (source / "src").mkdir()
            sl = source.parent / "supervised-learning/results/nn"
            sl.mkdir(parents=True)
            (sl / "requirements.txt").write_text("")
            (source / "requirements.txt").write_text("")
            (source / "reproduce.py").write_text("")
            notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}
            for name in ("baseline", "ro", "optimizers", "regularization", "comparison"):
                (source / f"{name}.ipynb").write_text(json.dumps(notebook))
            workspace = prepare_workspace(source, "check")
            self.assertFalse((workspace / "neural-optimization/results").exists())
            self.assertEqual((workspace / "supervised-learning").resolve(), (source.parent / "supervised-learning").resolve())
            self.assertEqual(prepare_workspace(source, "check"), workspace)
            (source / "src/new.py").write_text("changed = True\n")
            with self.assertRaisesRegex(ValueError, "Choose a new name"):
                prepare_workspace(source, "check")

    def test_current_table_uses_corrected_adamw_and_recorded_minima(self):
        table = current_results(REPO)
        self.assertEqual(len(table), 126)
        adamw = table[table.condition == "AdamW"]
        self.assertEqual(len(adamw), 9)
        self.assertTrue(adamw.evidence.eq("post-hoc correction").all())
        self.assertTrue(adamw.stage.eq("decay_correction").all())
        self.assertTrue((table.best_val_loss <= table.selected_val_loss + 1e-6).all())
        for row in adamw.itertuples():
            history = pd.read_csv(REPO / "neural-optimization/results/optimizers/decay_correction" /
                                  row.run / "history.csv")
            self.assertAlmostEqual(row.best_val_loss, history.val_loss.min(), places=12)


if __name__ == "__main__":
    unittest.main()
