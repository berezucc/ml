from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter
import json
import numpy as np
import pandas as pd
from common import ROOT, CP, SEEDS, Grid, environment
import control
import deep

OUT = ROOT / "results/extended"
BUDGET = 100_000


def rollouts(policy, seed, final):
    base = (300000 if final else 100000) + 1000 * seed
    with environment(CP) as env:
        for episode in range(100 if final else 30):
            obs, _ = env.reset(seed=base + episode)
            steps = right = 0
            while True:
                action = int(policy(obs))
                right += action
                obs, _, end, cut, _ = env.step(action)
                steps += 1
                if end or cut:
                    break
            yield (episode, base + episode, steps, right)


def run(job):
    method, loss, seed = job
    folder = OUT / loss
    folder.mkdir(parents=True, exist_ok=True)
    rows = []

    evaluation_seconds = 0.0

    def measure(step, policy):
        nonlocal evaluation_seconds
        started = perf_counter()
        for split in ["development", "final"] if step == BUDGET else ["development"]:
            for episode, initial_seed, length, right in rollouts(
                policy, seed, split == "final"
            ):
                rows.append(
                    (
                        method,
                        loss,
                        seed,
                        step,
                        split,
                        episode,
                        initial_seed,
                        length,
                        right,
                    )
                )

        evaluation_seconds += perf_counter() - started

    if loss == "tabular":
        model = control.train(
            (CP, "coarse", method, seed, 1),
            budget=BUDGET,
            out=folder,
            evaluate_dev=False,
        )
        training_seconds = model["seconds"]
        policy = np.load(folder / (model["tag"] + ".npy"))
        grid = Grid("coarse")
        measure(BUDGET, lambda x: policy[grid.encode(x)])
    else:
        elapsed = deep.train(
            seed,
            method == "DoubleDQN",
            budget=BUDGET,
            loss=loss,
            out=folder,
            checkpoint=measure,
        )
        training_seconds = elapsed - evaluation_seconds
    return rows, dict(
        method=method,
        loss=loss,
        seed=seed,
        training_seconds=training_seconds,
        evaluation_seconds=evaluation_seconds,
    )


if __name__ == "__main__":
    start = perf_counter()
    jobs = list(product(["DQN", "DoubleDQN"], ["huber", "squared"], SEEDS)) + list(
        product(["SARSA", "Q"], ["tabular"], SEEDS)
    )
    with ProcessPoolExecutor(5) as pool:
        runs = list(pool.map(run, jobs))
    rows = [row for batch, _ in runs for row in batch]
    pd.DataFrame([t for _, t in runs]).to_csv(OUT / "run_costs.csv", index=False)
    frame = pd.DataFrame(
        rows,
        columns=[
            "method",
            "loss",
            "seed",
            "steps",
            "split",
            "episode",
            "reset_seed",
            "return",
            "right_actions",
        ],
    )
    frame.to_csv(OUT / "rollouts.csv", index=False)
    scores = (
        frame.groupby(["method", "loss", "seed", "steps", "split"])["return"]
        .mean()
        .rename("score")
        .reset_index()
    )
    scores.to_csv(OUT / "seeds.csv", index=False)
    summary = (
        scores.groupby(["method", "loss", "steps", "split"])
        .score.agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.to_csv(OUT / "summary.csv", index=False)
    final = scores[(scores.split == "final") & (scores.loss != "tabular")]
    paired = final.pivot(index=["loss", "seed"], columns="method", values="score")
    paired["double_minus_vanilla"] = paired.DoubleDQN - paired.DQN
    paired.to_csv(OUT / "paired.csv")
    (OUT / "timing.json").write_text(
        json.dumps(
            {
                "wall_seconds": perf_counter() - start,
                "training_steps": len(jobs) * BUDGET,
                "workers": 5,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary[summary.split == "final"].to_string(index=False))
