import pandas as pd
import numpy as np
import json
import joblib
from .core import (
    SCALE_COLS, evaluate, make_model, state_digest, load_development,
    prepare_fold, load_model
)
from time import perf_counter
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.functional import cross_entropy
from .artifacts import (
    code_hash, complete_run, environment, file_hash, provenance,
    run_directory, write_json
)
import torch


class AdamNoBias(torch.optim.Optimizer):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, bias_correction=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                     weight_decay=weight_decay, bias_correction=bias_correction))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Sparse gradients are not supported.")
                if group["weight_decay"]:
                    gradient = gradient.add(parameter, alpha=group["weight_decay"])
                state = self.state[parameter]
                if not state:
                    state.update(step=0, mean=torch.zeros_like(parameter), square=torch.zeros_like(parameter))
                state["step"] += 1
                state["mean"].mul_(beta1).add_(gradient, alpha=1 - beta1)
                state["square"].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                mean, square = state["mean"], state["square"]
                if group["bias_correction"]:
                    mean = mean / (1 - beta1 ** state["step"])
                    square = square / (1 - beta2 ** state["step"])
                parameter.addcdiv_(mean, square.sqrt().add_(group["eps"]), value=-group["lr"])


def make_optimizer(model, config):
    method, lr = config["method"], config["lr"]
    if method in {"SGD", "Momentum", "Nesterov"}:
        return torch.optim.SGD(model.parameters(), lr=lr,
                               momentum=0 if method == "SGD" else 0.9,
                               nesterov=method == "Nesterov", weight_decay=config.get("weight_decay", 0))
    settings = dict(lr=lr, betas=(config.get("beta1", 0.9), config.get("beta2", 0.999)),
                    eps=1e-8, weight_decay=config.get("weight_decay", 0))
    if method == "AdamBeta0":
        settings["betas"] = (0.0, settings["betas"][1])
    if method == "AdamNoBias":
        return AdamNoBias(model.parameters(), **settings)
    if method == "AdamW":
        return torch.optim.AdamW(model.parameters(), **settings)
    if method in {"Adam", "AdamBeta0", "AdamL2"}:
        return torch.optim.Adam(model.parameters(), **settings)
    raise ValueError(f"Unknown optimizer: {method}")


def train_gradient(data, config, seed, epochs=100, batch_size=128):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = make_model(data["train_X"].shape[1])
    initial_state = state_digest(model)
    dropout = config.get("dropout", 0.0)
    if dropout:
        for index in (1, 3):
            model[index] = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
    torch.manual_seed(30000 + seed)
    order_rng = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator().manual_seed(20000 + seed)
    optimizer = make_optimizer(model, config)
    inputs, targets = data["train_X"], data["train_y"]
    patience = config.get("patience")
    best_loss, stale, best_epoch = float("inf"), 0, 0
    best_state, history = None, []
    updates, diagnostic_evals = 0, 0
    training_seconds, diagnostic_seconds = 0.0, 0.0
    started = perf_counter()
    with threadpool_limits(limits=1):
        for epoch in range(epochs + 1):
            if epoch:
                tick = perf_counter()
                model.train()
                order = torch.randperm(len(inputs), generator=order_rng)
                for batch in order.split(batch_size):
                    values = inputs[batch]
                    if config.get("input_noise", 0):
                        values = values.clone()
                        values[:, :len(SCALE_COLS)] += config["input_noise"] * torch.randn(
                            (len(batch), len(SCALE_COLS)), generator=noise_rng)
                    optimizer.zero_grad(set_to_none=True)
                    loss = cross_entropy(model(values), targets[batch],
                                         label_smoothing=config.get("label_smoothing", 0.0))
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite training loss at update {updates}.")
                    loss.backward()
                    optimizer.step()
                    updates += 1
                training_seconds += perf_counter() - tick
            tick = perf_counter()
            row = {"epoch": epoch, "gradient_evals": updates}
            for split in ["train", "val"]:
                scores = evaluate(model, data[f"{split}_X"], data[f"{split}_y"])
                row.update({f"{split}_{key}": value for key, value in scores.items()})
                diagnostic_evals += 1
            diagnostic_seconds += perf_counter() - tick
            row.update(training_seconds=training_seconds, elapsed_seconds=perf_counter() - started)
            history.append(row)
            if row["val_loss"] < best_loss:
                best_loss, best_epoch, stale = row["val_loss"], epoch, 0
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            else:
                stale += 1
            if patience and stale >= patience:
                break
        if patience:
            model.load_state_dict(best_state)
        tick = perf_counter()
        final = {}
        for split in ["train", "val"]:
            final.update({f"{split}_{key}": value for key, value in
                          evaluate(model, data[f"{split}_X"], data[f"{split}_y"]).items()})
            diagnostic_evals += 1
        diagnostic_seconds += perf_counter() - tick
    summary = {"gradient_evals": updates, "diagnostic_evals": diagnostic_evals,
               "training_seconds": training_seconds, "diagnostic_seconds": diagnostic_seconds,
               "elapsed_seconds": perf_counter() - started, "epochs_run": epoch,
               "best_epoch": best_epoch, "best_val_loss": best_loss,
               "restored_best": bool(patience), "initial_state_sha256": initial_state,
               "state_sha256": state_digest(model), **final}
    return model.eval(), pd.DataFrame(history), summary


def run_gradient(repo, part, stage, configs, folds=(1,), seeds=(44,), epochs=100):
    root = repo / f"neural-optimization/results/{part}/{stage}"
    X, y, fold_ids = load_development(repo / "supervised-learning")
    common = {
        "part": part, "stage": stage, "epochs": epochs, "batch_size": 128,
        "environment": environment(),
        "data_sha256": file_hash(repo / "supervised-learning/data/base/development.csv"),
        "folds_sha256": file_hash(repo / "supervised-learning/results/nn/cv_folds.csv"),
        "code_sha256": code_hash(repo, f"{part}.ipynb"),
    }
    rows = []
    for fold in folds:
        for seed in seeds:
            tick = perf_counter()
            data = prepare_fold(X, y, fold_ids, fold)
            preprocessing_seconds = perf_counter() - tick
            for candidate in configs:
                config = {**common, "candidate": candidate, "fold": fold, "seed": seed}
                prefix = f"{candidate['id']}_fold{fold}_seed{seed}"
                directory, reused = run_directory(root, prefix, config)
                if not reused:
                    try:
                        write_json(directory / "provenance.json", provenance(repo))
                        model, history, summary = train_gradient(data, candidate, seed, epochs=epochs)
                        row = {"part": part, "stage": stage, "run": directory.name,
                               "config_id": candidate["id"], "method": candidate["method"],
                               "fold": fold, "seed": seed, "status": "complete",
                               "preprocessing_seconds": preprocessing_seconds, **summary}
                        tick = perf_counter()
                        torch.save({"state_dict": model.state_dict(), "hidden": [32, 32],
                                    "input_size": 23, "labels": [1, 2, 3, 4, 5]}, directory / "model.pt")
                        joblib.dump(data["preprocessing"], directory / "preprocessing.joblib")
                        np.savez(directory / "rows.npz", train=data["train_ids"], val=data["val_ids"])
                        history.to_csv(directory / "history.csv", index=False)
                        assert state_digest(load_model(directory / "model.pt")) == state_digest(model)
                        row["persistence_seconds"] = perf_counter() - tick
                        write_json(directory / "summary.json", row)
                        complete_run(directory, ["model.pt", "preprocessing.joblib", "rows.npz",
                                                 "history.csv", "summary.json", "provenance.json"])
                    except BaseException as error:
                        write_json(directory / "status.json", {
                            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                            "error": repr(error),
                        })
                        raise
                row = json.loads((directory / "summary.json").read_text())
                rows.append(row)
                print(f"{part}/{stage}: {prefix}, loss={row['val_loss']:.6f}, "
                      f"{row['gradient_evals']} updates" + (" (loaded)" if reused else ""), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(root / "summary.csv", index=False)
    return table


def select_by_group(table, configs, group="method"):
    scores = table.groupby([group, "config_id"]).agg(
        val_loss=("val_loss", "mean"), val_std=("val_loss", "std"), folds=("fold", "nunique")
    ).reset_index()
    selected = scores.sort_values([group, "val_loss", "val_std", "config_id"]).groupby(group).head(1)
    ids = set(selected.config_id)
    return [candidate for candidate in configs if candidate["id"] in ids], scores
