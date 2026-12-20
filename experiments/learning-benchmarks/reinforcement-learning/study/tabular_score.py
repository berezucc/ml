from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import json

import numpy as np
import pandas as pd
from common import CP, ROOT, SEEDS, Grid, environment
from control import train

OUT = ROOT / "results/tabular_score"
CASES = [(0, 0), (0.1, 0), (0.2, 0), (0.1, 0.04), (0.2, 0.04)]
METHODS = ["SARSA", "Q"]


class ProjectedGrid(Grid):
    def __init__(self, lookahead, centering):
        super().__init__("coarse")
        self.lookahead = lookahead
        self.centering = centering

    def encode(self, observation):
        x, v, theta, w = map(float, observation)
        angle = theta + self.lookahead * w + self.centering * (x + v)
        return super().encode((x, v, angle, w))


def run(job):
    split, method, seed, case = job
    t, c = CASES[case]
    grid = ProjectedGrid(t, c) if case else Grid("coarse")
    folder = OUT / split / str(case)
    folder.mkdir(parents=True, exist_ok=True)
    fit = train(
        (CP, "coarse", method, seed, 1),
        budget=100000,
        out=folder,
        evaluate_dev=False,
        encoder=grid,
    )
    policy = np.load(folder / (fit["tag"] + ".npy"))
    base, n = (910000, 30) if split == "development" else (920000, 100)
    rows = []
    with environment(CP) as env:
        for start in range(base, base + n):
            obs, _ = env.reset(seed=start)
            length = 0
            while True:
                obs, _, end, cut, _ = env.step(int(policy[grid.encode(obs)]))
                length += 1
                if end or cut:
                    break
            rows.append((split, method, seed, case, t, c, start, length))
    return rows


def collect(pool, jobs):
    return pd.DataFrame(
        [r for batch in pool.map(run, jobs) for r in batch],
        columns=[
            "split",
            "method",
            "seed",
            "case",
            "lookahead",
            "centering",
            "start",
            "length",
        ],
    )


def main():
    begin = perf_counter()
    with ProcessPoolExecutor(5) as pool:
        dev = collect(pool, product(["development"], METHODS, SEEDS, range(len(CASES))))
        scores = dev.groupby(["method", "case"]).length.mean()
        chosen = {m: int(scores[m].idxmax()) for m in METHODS}
        (OUT / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
        scores.to_csv(OUT / "development.csv")
        test = collect(
            pool,
            [
                ("test", m, s, i)
                for m, s in product(METHODS, range(201, 211))
                for i in sorted({0, chosen[m]})
            ],
        )
    pd.concat([dev, test]).to_csv(OUT / "rollouts.csv", index=False)
    groups = test.groupby(["method", "seed", "case"]).length
    stats = groups.agg(mean="mean", cap_rate=lambda a: (a == 500).mean())
    stats.to_csv(OUT / "per_seed.csv")
    draws = np.random.default_rng(422).integers(10, size=(50000, 10))
    summary = []
    for m in METHODS:
        means = stats.loc[m]["mean"].unstack()
        delta = (means[chosen[m]] - means[0]).to_numpy()
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        caps = stats.loc[m].groupby("case").cap_rate.mean()
        summary.append(
            dict(
                method=m,
                case=chosen[m],
                baseline=means[0].mean(),
                selected=means[chosen[m]].mean(),
                paired_gain=delta.mean(),
                lo=lo,
                hi=hi,
                wins=int(sum(delta > 0)),
                baseline_cap=caps[0],
                selected_cap=caps[chosen[m]],
            )
        )
    report = pd.DataFrame(summary)
    report.to_csv(OUT / "performance.csv", index=False)
    (OUT / "timing.json").write_text(
        json.dumps(
            dict(
                seconds=perf_counter() - begin,
                training_steps=(len(dev) // 30 + len(test) // 100) * 100000,
            ),
            indent=2,
        )
        + "\n"
    )
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
