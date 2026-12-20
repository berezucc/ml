# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["bettermdptools==0.11.0"]
# ///
"""Run the external solver on an exported finite model."""

import json
import sys
from pathlib import Path
from importlib.metadata import version

import numpy as np
from bettermdptools.algorithms.planner import Planner

if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    transitions = {s: dict(enumerate(row)) for s, row in enumerate(data["states"])}
    values, history, policy = Planner(transitions).value_iteration_vectorized(
        gamma=data["gamma"], theta=data["tol"], n_iters=1001, dtype=np.float64
    )
    if np.max(np.abs(history[-1] - history[-2])) >= data["tol"]:
        raise RuntimeError("Library VI did not meet the stopping tolerance")
    np.savez(
        path.with_suffix(".npz"),
        policy=[policy[s] for s in range(len(values))],
        sweeps=len(history) - 1,
        values=values,
        library=version("bettermdptools"),
    )
