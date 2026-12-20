from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import json
import numpy as np
import pandas as pd
from common import ROOT, CP, SEEDS, environment
from deep import train

OUT = ROOT / "results/dqn_replication"
METHODS = ["DQN", "DoubleDQN"]
LOSSES = ["huber", "squared"]


def replay(path):
    with np.load(path) as weights:
        w, b, v, c = [weights[f"p{i}"] for i in range(4)]
    rows = []
    scale = np.array([2.4, 2, 0.21, 2])
    with environment(CP) as env:
        for start in range(800000, 800100):
            obs, _ = env.reset(seed=start)
            last = None
            changes = right = steps = 0
            while True:
                action = int((np.maximum(0, (obs / scale) @ w + b) @ v + c).argmax())
                changes += last is not None and last != action
                right += action
                last = action
                obs, _, end, cut, _ = env.step(action)
                steps += 1
                if end or cut:
                    cp = env.unwrapped
                    x, _, theta, _ = cp.state
                    flags = [
                        k
                        for k, failed in [
                            ("position", abs(x) > cp.x_threshold),
                            ("angle", abs(theta) > cp.theta_threshold_radians),
                        ]
                        if failed
                    ]
                    reason = "+".join(flags) if end else "time_limit"
                    rows.append((start, steps, changes, right, reason))
                    break
    return rows


def run(job):
    seed, method, loss = job
    fresh = seed not in SEEDS
    folder = (OUT / "models" if fresh else ROOT / "results/extended") / loss
    training_seconds = None
    if fresh:
        folder.mkdir(parents=True, exist_ok=True)
        training_seconds = train(
            seed,
            method == "DoubleDQN",
            budget=100000,
            loss=loss,
            out=folder,
            checkpoint=lambda *_: None,
        )
    started = perf_counter()
    rows = [
        (seed, method, loss, fresh, *r) for r in replay(folder / f"{method}_{seed}.npz")
    ]
    return rows, dict(
        seed=seed,
        method=method,
        loss=loss,
        fresh=fresh,
        training_seconds=training_seconds,
        evaluation_seconds=perf_counter() - started,
    )


def analyze(df):
    means = (
        df.groupby(["fresh", "seed", "method", "loss"])["return"]
        .mean()
        .rename("score")
        .reset_index()
    )
    means.to_csv(OUT / "seeds.csv", index=False)
    d = means[means.fresh].pivot(
        index="seed", columns=["method", "loss"], values="score"
    )
    assert len(d) == 20 and d.notna().all().all()
    samples = np.random.default_rng(420).integers(20, size=(50000, 20))
    rows = []
    for a, b in [(("DoubleDQN", l), ("DQN", l)) for l in LOSSES] + [
        ((m, "squared"), (m, "huber")) for m in METHODS
    ]:
        diff = (d[a] - d[b]).to_numpy()
        lo, hi = np.quantile(diff[samples].mean(1), [0.025, 0.975])
        rows.append(
            dict(
                first="/".join(a),
                second="/".join(b),
                mean_first=d[a].mean(),
                mean_second=d[b].mean(),
                difference=diff.mean(),
                lo=lo,
                hi=hi,
                wins=sum(diff > 0),
                ties=sum(diff == 0),
                losses=sum(diff < 0),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "contrasts.csv", index=False)


if __name__ == "__main__":
    start = perf_counter()
    with ProcessPoolExecutor(5) as pool:
        runs = list(pool.map(run, product([*SEEDS, *range(101, 121)], METHODS, LOSSES)))
    records = [row for batch, _ in runs for row in batch]
    pd.DataFrame([t for _, t in runs]).to_csv(OUT / "run_costs.csv", index=False)
    df = pd.DataFrame(
        records,
        columns=[
            "seed",
            "method",
            "loss",
            "fresh",
            "reset_seed",
            "return",
            "switches",
            "right",
            "ending",
        ],
    )
    assert (
        len(df) == 10000
        and df.groupby(["seed", "method", "loss"]).reset_seed.nunique().eq(100).all()
    )
    df.to_csv(OUT / "episodes.csv", index=False)
    analyze(df)
    (OUT / "timing.json").write_text(
        json.dumps(
            dict(wall_seconds=perf_counter() - start, training_interactions=8000000),
            indent=2,
        )
        + "\n"
    )
