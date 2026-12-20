"""Compare CartPole planners on identical models and Gymnasium reset seeds."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from common import ROOT, SEEDS, Grid
from extension import rollouts
from planning import cartpole, solve


def export_model(matrices, rewards):
    states = []
    for s in range(rewards.shape[1]):
        actions = []
        for a, m in enumerate(matrices):
            start, end = m.indptr[s : s + 2]
            probs = m.data[start:end]
            row = [
                (float(p), int(nxt), rewards[a, s], False)
                for p, nxt in zip(probs, m.indices[start:end])
            ]
            terminal = 1.0 - probs.sum()
            if terminal:
                row.append((terminal, s, rewards[a, s], True))
            assert all(x[0] > 0 for x in row) and np.isclose(sum(x[0] for x in row), 1)
            actions.append(row)
        states.append(actions)
    return states


def main():
    gamma, tol = 0.97, 1e-5
    runs = []
    episodes = []
    with TemporaryDirectory() as temp:
        path = Path(temp) / "model.json"
        for name in ["coarse", "fine"]:
            grid = Grid(name)
            for seed in SEEDS:
                mats, rewards = cartpole(grid, seed)
                ours, trace = solve(mats, rewards, "VI", gamma, tol)
                path.write_text(
                    json.dumps(
                        dict(states=export_model(mats, rewards), gamma=gamma, tol=tol)
                    )
                )
                subprocess.run(
                    [
                        "uv",
                        "run",
                        "--script",
                        str(ROOT / "study/bettermdp_worker.py"),
                        str(path),
                    ],
                    check=True,
                )
                with np.load(path.with_suffix(".npz")) as result:
                    theirs = result["policy"]
                    values = result["values"]
                    sweeps = int(result["sweeps"])
                    library = str(result["library"])
                q = rewards + gamma * np.stack([m @ values for m in mats])
                disagreement = ours != theirs
                runs.append(
                    dict(
                        grid=name,
                        seed=seed,
                        states=grid.size,
                        gamma=gamma,
                        tolerance=tol,
                        library=library,
                        local_sweeps=len(trace),
                        library_sweeps=sweeps,
                        disagreements=int(disagreement.sum()),
                        max_action_gap_on_disagreements=np.max(
                            abs(q[1] - q[0]), where=disagreement, initial=0.0
                        ),
                    )
                )
                for solver, policy in [("local", ours), ("bettermdptools", theirs)]:
                    for i, start, score, _ in rollouts(
                        lambda obs: policy[grid.encode(obs)], seed, True
                    ):
                        episodes.append((name, seed, solver, i, start, score))
    out = ROOT / "results/vi_comparison"
    out.mkdir(exist_ok=True)
    pd.DataFrame(runs).to_csv(out / "models.csv", index=False)
    df = pd.DataFrame(
        episodes, columns=["grid", "seed", "solver", "episode", "reset_seed", "score"]
    )
    df.to_csv(out / "rollouts.csv", index=False)
    means = df.groupby(["grid", "solver", "seed"]).score.mean()
    summary = means.groupby(["grid", "solver"]).agg(["mean", "std"])
    summary.to_csv(out / "performance.csv")
    print(summary)


if __name__ == "__main__":
    main()
