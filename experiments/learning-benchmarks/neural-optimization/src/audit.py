import numpy as np
import pandas as pd
import hashlib
import json
import math
from .core import load_model, state_digest
from .artifacts import file_hash, verify_artifacts
import torch


def audit_runs(repo):
    root = repo / "neural-optimization/results/ro"
    rows = []
    stages = ["smoke", "screening", "confirmation", "main"]
    if (root / "replay/summary.csv").exists():
        stages.append("replay")
    for stage in stages:
        active = pd.read_csv(root / stage / "summary.csv")
        active_names = set() if stage == "replay" else set(active.run)
        for path in sorted((root / stage).glob("*/status.json")):
            directory = path.parent
            status = json.loads(path.read_text())
            config = json.loads((directory / "config.json").read_text())
            identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
            assert directory.name.endswith(identifier)
            trace = pd.read_csv(directory / "trace.csv")
            np.testing.assert_array_equal(trace.function_evals, np.arange(1, len(trace) + 1))
            assert (np.diff(trace.best_loss) <= 0).all()
            assert len(trace) <= config["budget"]
            if status["status"] == "complete":
                manifest = json.loads((directory / "artifacts.json").read_text())
                assert all(file_hash(directory / name) == digest for name, digest in manifest.items())
                summary = json.loads((directory / "summary.json").read_text())
                assert summary["function_evals"] == len(trace) == config["budget"]
                seconds = summary["search_seconds"]
                model = load_model(directory / "model.pt")
                assert state_digest(model) == summary["state_sha256"]
                baseline = load_model(repo / "neural-optimization/results/baseline" / config["baseline_run"] / "model.pt")
                for name, parameter in model.named_parameters():
                    if not name.startswith("4."):
                        torch.testing.assert_close(parameter, baseline.state_dict()[name], rtol=0, atol=0)
            else:
                assert directory.name not in active_names
                assert status["function_evals"] == len(trace)
                seconds = float(trace.seconds.iloc[-1]) if len(trace) else 0.0
            rows.append({"stage": stage, "run": directory.name, "method": config["candidate"]["method"],
                         "fold": config["fold"], "seed": config["seed"], "status": status["status"],
                         "active": directory.name in active_names, "function_evals": len(trace),
                         "recorded_search_seconds": seconds})
    ledger = pd.DataFrame(rows)
    accounting = ledger.groupby(["stage", "status", "active"]).agg(
        runs=("run", "size"), function_evals=("function_evals", "sum"),
        recorded_search_seconds=("recorded_search_seconds", "sum"),
    ).reset_index()
    ledger.to_csv(root / "run_ledger.csv", index=False)
    accounting.to_csv(root / "accounting.csv", index=False)
    return accounting


def audit_study(repo):
    root = repo / 'neural-optimization/results'
    audit_runs(repo)
    ro = pd.read_csv(root / 'ro/run_ledger.csv')
    records = []
    for row in ro.to_dict('records'):
        records.append({**row, 'part': 'ro', 'gradient_evals': 0,
                        'seconds': row['recorded_search_seconds'], 'time_scope': 'search',
                        'diagnostic_evals': None})
    for part in ('baseline', 'optimizers', 'regularization'):
        pattern = '*/status.json' if part == 'baseline' else '*/*/status.json'
        for path in sorted((root / part).glob(pattern)):
            directory = path.parent
            stage = 'references' if part == 'baseline' else directory.parent.name
            status = json.loads(path.read_text())
            config = json.loads((directory / 'config.json').read_text())
            identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
            assert directory.name.endswith(identifier)
            summary_path = directory / 'summary.json'
            row = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if status['status'] == 'complete':
                verify_artifacts(directory)
                history = pd.read_csv(directory / 'history.csv')
                ids = np.load(directory / 'rows.npz')
                assert set(ids['train']).isdisjoint(ids['val'])
                expected = math.ceil(len(ids['train']) / config['batch_size'])
                np.testing.assert_array_equal(history.gradient_evals, history.epoch * expected)
                assert row['gradient_evals'] == int(history.gradient_evals.iloc[-1])
                if part != 'baseline':
                    assert row['diagnostic_evals'] == 2 * len(history) + 2
                    selected = history.loc[history.val_loss.idxmin()] if row['restored_best'] else history.iloc[-1]
                    np.testing.assert_allclose(row['val_loss'], selected.val_loss, rtol=1e-6, atol=1e-7)
            summary_file = root / part / ('summary.csv' if part == 'baseline' else f'{stage}/summary.csv')
            active = directory.name in set(pd.read_csv(summary_file).run) if summary_file.exists() else False
            if stage == 'replay' or (part == 'optimizers' and stage == 'adam_confirmation'):
                active = False
            records.append({'part': part, 'stage': stage, 'run': directory.name, 'status': status['status'],
                            'active': active, 'gradient_evals': row.get('gradient_evals', status.get('gradient_evals', 0)),
                            'function_evals': 0, 'diagnostic_evals': row.get('diagnostic_evals', 0),
                            'seconds': row.get('elapsed_seconds', 0), 'time_scope': 'training_and_diagnostics'})
    ledger = pd.DataFrame(records)
    accounting = ledger.groupby(['part', 'stage', 'status', 'active', 'time_scope']).agg(
        runs=('run', 'size'), gradient_evals=('gradient_evals', 'sum'),
        function_evals=('function_evals', 'sum'), seconds=('seconds', 'sum')).reset_index()
    ledger.to_csv(root / 'run_ledger.csv', index=False)
    accounting.to_csv(root / 'compute_accounting.csv', index=False)
    return ledger, accounting
