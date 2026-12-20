import pandas as pd
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(repo, notebook):
    digest = hashlib.sha256()
    root = repo / 'neural-optimization'
    cells = json.loads((root / notebook).read_text())['cells']
    source = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
    digest.update(json.dumps(source).encode())
    for path in sorted((root / 'src').glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def environment():
    packages = ["numpy", "pandas", "scikit-learn", "torch", "joblib", "threadpoolctl"]
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "device": "cpu", "threads": 1,
        "deterministic": True,
        "versions": {name: importlib.metadata.version(name) for name in packages},
    }


def provenance(repo):
    git_env = os.environ.copy()
    for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
        git_env.pop(key, None)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args],
                                       text=True, env=git_env).strip()
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain"))}


def run_directory(root, prefix, config):
    root = Path(root)
    if os.environ.get('OL_REBUILD') != '1':
        summary = root / 'summary.csv'
        table = pd.read_csv(summary) if summary.exists() else pd.DataFrame()
        if 'run' in table:
            candidates = [root / name for name in table.run
                          if name.startswith(prefix + '_')]
        elif (root / 'active.json').exists():
            active = json.loads((root / 'active.json').read_text())['directory']
            candidates = [root / active] if active.startswith(prefix + '_') else []
        else:
            candidates = [p.parent for p in root.glob(prefix + '_*/config.json')]
        matches = [p for p in candidates
                   if same_settings(json.loads((p / 'config.json').read_text()), config)]
        if len(matches) != 1:
            raise ValueError(f'Expected one saved run for {prefix}. Use reproduce.py for new training.')
        verify_artifacts(matches[0])
        return matches[0], True
    identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    directory = Path(root) / f"{prefix}_{identifier}"
    if directory.exists():
        saved = json.loads((directory / "config.json").read_text())
        if saved != config:
            raise ValueError(f"Run settings differ: {directory}")
        status = json.loads((directory / "status.json").read_text())
        if status["status"] != "complete":
            raise RuntimeError(f"Inspect unfinished run before retrying: {directory}")
        manifest = json.loads((directory / "artifacts.json").read_text())
        for name, expected in manifest.items():
            if file_hash(directory / name) != expected:
                raise ValueError(f"Saved artifact changed: {directory / name}")
        return directory, True
    directory.mkdir(parents=True)
    write_json(directory / "config.json", config)
    write_json(directory / "status.json", {"status": "running"})
    return directory, False


def same_settings(saved, requested):
    # Saved results retain their original source and environment records.
    ignored = {'code_sha256', 'environment'}
    return ({k: v for k, v in saved.items() if k not in ignored}
            == {k: v for k, v in requested.items() if k not in ignored})


def save_lock(path, config):
    if path.exists():
        saved = json.loads(path.read_text())
        matches = saved == config if os.environ.get('OL_REBUILD') == '1' else same_settings(saved, config)
        if not matches:
            raise ValueError(f'Evaluation settings changed: {path}')
        return saved
    if os.environ.get('OL_REBUILD') != '1':
        raise ValueError(f'Missing saved evaluation: {path}. Use reproduce.py for a fresh run.')
    write_json(path, config)
    return config


def complete_run(directory, names):
    write_json(directory / "artifacts.json", {name: file_hash(directory / name) for name in names})
    write_json(directory / "status.json", {"status": "complete"})


def verify_artifacts(directory):
    status = json.loads((directory / 'status.json').read_text())
    if status['status'] != 'complete':
        raise ValueError(f'Incomplete run: {directory}')
    manifest = json.loads((directory / 'artifacts.json').read_text())
    for name, expected in manifest.items():
        if file_hash(directory / name) != expected:
            raise ValueError(f'Artifact changed: {directory / name}')
