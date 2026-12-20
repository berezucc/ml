import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


NOTEBOOKS = ("baseline", "ro", "optimizers", "regularization", "comparison")
STAGES = (
    ("baseline", True), ("ro", True), ("optimizers", True),
    ("regularization", True), ("comparison", True),
    ("optimizers", False), ("regularization", False), ("comparison", False),
)


def source_hash(path):
    if path.suffix == ".ipynb":
        notebook = nbformat.read(path, as_version=4)
        content = [(c.cell_type, c.source, c.metadata.get("tags", [])) for c in notebook.cells]
        data = json.dumps(content, sort_keys=True).encode()
    else:
        data = path.read_bytes()
    return hashlib.sha256(data).hexdigest()


def prepare_workspace(source, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Use a short workspace name containing letters, digits, - or _.")
    files = [source / f"{name}.ipynb" for name in NOTEBOOKS]
    files += sorted((source / "src").glob("*.py"))
    files += [source / "reproduce.py", source / "requirements.txt"]
    files += [source.parent / "supervised-learning/results/nn/requirements.txt"]
    protocol = {
        "source": str(source.resolve()),
        "files": {str(p.relative_to(source.parent)): source_hash(p)
                  for p in files},
        "metric_atol": 0.002,
        "loss_atol": 0.0001,
        "kernel_environment": "Remove DYLD_LIBRARY_PATH and DYLD_FALLBACK_LIBRARY_PATH for this run.",
        "interpretation": "Reproduction of an existing study, not a new untouched test evaluation.",
    }
    workspace = source / "reproductions" / name
    marker = workspace / "reproduction.json"
    if workspace.is_symlink():
        raise ValueError("The reproduction workspace must not be a symlink.")
    if workspace.exists():
        if not marker.exists() or json.loads(marker.read_text()) != protocol:
            raise ValueError("Workspace source changed. Choose a new name.")
    else:
        workspace.mkdir(parents=True)
        marker.write_text(json.dumps(protocol, indent=2) + "\n")
    output = workspace / "neural-optimization"
    output.mkdir(exist_ok=True)
    for link, target in [(workspace / "supervised-learning", source.parent / "supervised-learning"),
                         (output / "src", source / "src")]:
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise ValueError(f"Unexpected input link: {link}")
        elif link.exists():
            raise ValueError(f"Input path already exists: {link}")
        else:
            link.symlink_to(target.resolve(), target_is_directory=True)
    for name in NOTEBOOKS:
        shutil.copy2(source / f"{name}.ipynb", output / f"{name}.ipynb")
    return workspace


def execute_notebook(workspace, name, skip_reports, kernel, rebuild=True):
    path = workspace / "neural-optimization" / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
        tags = cell.metadata.get("tags", [])
        cell.metadata["tags"] = [t for t in tags if t != "skip-execution"]
        if skip_reports and "final-results" in tags:
            cell.metadata["tags"].append("skip-execution")
    print(f"Running {name}: {'training/evaluation' if skip_reports else 'complete results'}", flush=True)
    manager = KernelManager(kernel_name=kernel)
    kernel_env = os.environ.copy()
    kernel_env["OL_REBUILD"] = "1" if rebuild else "0"
    for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
        manager.kernel_spec.env.pop(key, None)
        kernel_env.pop(key, None)
    try:
        NotebookClient(notebook, timeout=1200, kernel_name=kernel,
                       km=manager, resources={"metadata": {"path": str(path.parent)}}).execute(
                           env=kernel_env, cleanup_kc=True)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        for cell in notebook.cells:
            cell.metadata.pop("execution", None)
            cell.metadata["tags"] = [t for t in cell.metadata.get("tags", []) if t != "skip-execution"]
            if not cell.metadata.get("tags"):
                cell.metadata.pop("tags", None)
        nbformat.write(notebook, path)


def compare_results(source, workspace):
    protocol = json.loads((workspace / "reproduction.json").read_text())
    rows = []
    for part, stage in [("baseline", ""), ("ro", "main"), ("optimizers", "main"),
                        ("regularization", "main"), ("optimizers", "decay_correction")]:
        relative = f"neural-optimization/results/{part}/{stage}/summary.csv"
        original = pd.read_csv(source / relative)
        reproduced = pd.read_csv(workspace / relative)
        keys = ["fold", "seed"] if part == "baseline" else ["config_id", "fold", "seed"]
        joined = original.merge(reproduced, on=keys, how="outer", suffixes=("_original", "_reproduced"),
                                indicator=True, validate="one_to_one")
        for row in joined.to_dict("records"):
            values = {"part": part, "stage": stage, **{k: row[k] for k in keys},
                      "same_selection": row["_merge"] == "both"}
            within = values["same_selection"]
            for metric in ("val_loss", "val_accuracy", "val_macro_f1", "val_balanced_accuracy"):
                delta = abs(row[metric + "_reproduced"] - row[metric + "_original"])
                tolerance = protocol["loss_atol" if metric == "val_loss" else "metric_atol"]
                values[metric + "_abs_change"] = delta
                within = within and delta <= tolerance
            values["within_tolerance"] = bool(within)
            rows.append(values)
    table = pd.DataFrame(rows)
    table.to_csv(workspace / "reproduction_comparison.csv", index=False)
    if not table.within_tolerance.all():
        print("Some selections or metrics differ from the historical run. Inspect reproduction_comparison.csv.")
    return table.groupby(["part", "stage"], dropna=False).agg(
        comparisons=("within_tolerance", "size"), within_tolerance=("within_tolerance", "sum"),
        max_loss_change=("val_loss_abs_change", "max"), max_f1_change=("val_macro_f1_abs_change", "max")
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Rebuild OL results in an isolated local workspace.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--kernel", default="ml-benchmarks")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    workspace = prepare_workspace(source, args.name)
    for name, skip_reports in STAGES:
        execute_notebook(workspace, name, skip_reports, args.kernel)
    comparison = compare_results(source.parent, workspace)
    print(comparison.to_string(index=False))
    print(f"Completed: {workspace}")


if __name__ == "__main__":
    main()
