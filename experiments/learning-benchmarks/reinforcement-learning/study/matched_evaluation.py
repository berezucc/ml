import numpy as np
import pandas as pd
from common import ROOT, CP, Grid
from extension import OUT, rollouts


def compare():
    runs = pd.read_csv(ROOT / "results/tables/per_seed.csv")
    planners = runs[runs.selected & (runs.env == CP) & runs.method.isin(["VI", "PI"])]
    records = []
    for run in planners.itertuples():
        tag = f"{CP}_{run.grid}_{run.method}_{run.seed}_{run.case}"
        policy = np.load(ROOT / "results/study" / (tag + ".npy"))
        grid = Grid(run.grid)
        for episode, start, score, right in rollouts(
            lambda x: policy[grid.encode(x)], run.seed, True
        ):
            records.append(
                (run.method, "planner", run.seed, episode, start, score, right)
            )
    columns = [
        "method",
        "loss",
        "seed",
        "episode",
        "reset_seed",
        "return",
        "right_actions",
    ]
    planning = pd.DataFrame(records, columns=columns)
    learners = pd.read_csv(OUT / "rollouts.csv").query("split == 'final'")
    data = pd.concat([planning, learners[columns]], ignore_index=True)
    groups = data.groupby(["method", "loss"])
    assert len(groups) == 8 and groups.reset_seed.nunique().eq(500).all()
    assert data.groupby("reset_seed").size().eq(8).all()
    planning.to_csv(OUT / "planner_rollouts.csv", index=False)
    seed_means = data.groupby(["method", "loss", "seed"])["return"].mean()
    seed_means.groupby(["method", "loss"]).agg(["mean", "std", "count"]).to_csv(
        OUT / "matched_performance.csv"
    )


if __name__ == "__main__":
    compare()
