"""Replay selected fits and compare their decisions with a fixed CartPole rule."""

import json
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from common import CP, Grid, environment
from tabular_score import CASES, METHODS, OUT, ProjectedGrid


def load_policy(method, seed, case):
    name = f"test/{case}/{CP}_coarse_{method}_{seed}_1.npy"
    if (OUT / name).exists():
        return np.load(OUT / name)
    with ZipFile(OUT / "fits.zip") as archive:
        return np.load(BytesIO(archive.read(name)))


def main():
    selected = json.loads((OUT / "selection.json").read_text())
    fits = [
        (m, s, ProjectedGrid(*CASES[selected[m]]), load_policy(m, s, selected[m]))
        for m in METHODS
        for s in range(201, 211)
    ]
    grid = ProjectedGrid(0.1, 0.04)
    coarse = Grid("coarse")
    replay = []
    baseline = []
    with environment(CP) as env:
        for m, seed, g, policy in fits:
            lengths = []
            for reset in range(930000, 930100):
                obs, _ = env.reset(seed=reset)
                for step in range(1, 501):
                    obs, _, end, cut, _ = env.step(int(policy[g.encode(obs)]))
                    if end or cut:
                        break
                lengths.append(step)
            replay.append((m, seed, np.mean(lengths), lengths.count(500)))
        for base in (920000, 940000):
            visits = np.zeros((2, 324, 2), int)
            observations = []
            actions = []
            lengths = []
            for reset in range(base, base + 100):
                obs, _ = env.reset(seed=reset)
                for step in range(1, 501):
                    x, v, t, w = map(float, obs)
                    action = int(t + 0.1 * w + 0.04 * (x + v) >= 0)
                    observations.append(obs)
                    actions.append(action)
                    for counts, g in zip(visits, [coarse, grid]):
                        counts[g.encode(obs), action] += 1
                    obs, _, end, cut, _ = env.step(action)
                    if end or cut:
                        break
                lengths.append(step)
            for m, case in selected.items():
                selected_grid = ProjectedGrid(*CASES[case])
                encoded = np.array([selected_grid.encode(o) for o in observations])
                for method, seed, _, policy in fits:
                    if method != m:
                        continue
                    baseline.append(
                        (
                            base,
                            m,
                            seed,
                            np.mean(lengths),
                            lengths.count(500),
                            np.mean(policy[encoded] == actions),
                            *(int(np.sum(c.min(axis=1) > 0)) for c in visits),
                        )
                    )
    pd.DataFrame(replay, columns=["method", "seed", "mean", "capped"]).to_csv(
        OUT / "replay.csv", index=False
    )
    pd.DataFrame(
        baseline,
        columns=[
            "reset_base",
            "method",
            "seed",
            "rule_mean",
            "rule_capped",
            "agreement_on_rule_trajectory",
            "coarse_bins_with_both_actions",
            "projected_bins_with_both_actions",
        ],
    ).to_csv(OUT / "rule_comparison.csv", index=False)


if __name__ == "__main__":
    main()
