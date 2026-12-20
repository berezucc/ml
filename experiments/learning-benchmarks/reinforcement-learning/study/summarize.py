import json
import numpy as np
import pandas as pd
from common import BJ, CP, Grid, INDEX, STATES, OUT, ROOT, evaluate

TABLES = ROOT / "results/tables"
TABLES.mkdir(exist_ok=True)


def summarize():
    planning = pd.read_csv(OUT / "planning.csv")
    control = pd.read_csv(OUT / "control.csv")
    data = pd.concat([planning, control], ignore_index=True)
    keys = ["env", "method", "grid", "case"]
    metrics = [
        "dev",
        "seconds",
        "steps",
        "episodes",
        "iterations",
        "sweeps",
        "model_seconds",
    ]
    sweep = data.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    sweep.columns = ["_".join(filter(None, k)) for k in sweep.columns]
    settings = (
        data[keys + ["gamma", "tol", "alpha", "horizon"]].drop_duplicates().copy()
    )
    settings.loc[settings.alpha.notna(), "gamma"] = 0.97
    sweep = sweep.merge(settings, on=keys)
    sweep = sweep.sort_values(
        ["dev_mean", "case", "grid"], ascending=[False, True, True], kind="stable"
    )
    per_grid = sweep.drop_duplicates(keys[:3])
    winners = per_grid.drop_duplicates(keys[:2])[keys]
    sweep.to_csv(TABLES / "sensitivity.csv", index=False)
    selected = data.merge(per_grid[keys], on=keys).merge(
        winners.assign(selected=True), on=keys, how="left"
    )
    selected["selected"] = selected.selected.eq(True)
    finals = []
    traces = []
    rollout = []
    maps = []
    for row in selected.itertuples():
        policy = np.load(OUT / (row.tag + ".npy"))
        encode = INDEX.__getitem__ if row.env == BJ else Grid(row.grid).encode
        scores = evaluate(row.env, lambda obs: policy[encode(obs)], row.seed, True)
        info = dict(
            env=row.env,
            method=row.method,
            grid=row.grid,
            seed=row.seed,
            case=row.case,
            selected=row.selected,
        )
        finals.append(
            dict(**info, score=scores.mean(), seconds=row.seconds, steps=row.steps)
        )
        rollout.extend(dict(**info, episode=i, score=s) for i, s in enumerate(scores))
        traces.append(pd.read_csv(OUT / (row.tag + "_trace.csv")).assign(**info))
        if row.env == BJ:
            maps.extend(
                dict(**info, total=t, dealer=d, ace=a, hit=p)
                for (t, d, a), p in zip(STATES, policy)
            )
    deep = pd.read_csv(OUT / "deep.csv").assign(
        env=CP, grid="continuous", case=0, selected=True
    )
    for row in deep.itertuples():
        tag = row.method + "_" + str(row.seed)
        scores = pd.read_csv(OUT / (tag + "_eval.csv"))["return"]
        info = dict(
            env=CP,
            method=row.method,
            grid="continuous",
            seed=row.seed,
            case=0,
            selected=True,
        )
        rollout.extend(dict(**info, episode=i, score=s) for i, s in enumerate(scores))
        traces.append(pd.read_csv(OUT / (tag + "_trace.csv")).assign(**info))
    pd.DataFrame(rollout).to_csv(TABLES / "rollouts.csv", index=False)
    final = pd.concat([pd.DataFrame(finals), deep], ignore_index=True)
    final.to_csv(TABLES / "per_seed.csv", index=False)
    summary = (
        final.groupby(["env", "method", "grid", "selected"])
        .agg(
            mean=("score", "mean"),
            sd=("score", "std"),
            seconds=("seconds", "mean"),
            seeds=("seed", "count"),
        )
        .reset_index()
    )
    summary.to_csv(TABLES / "performance.csv", index=False)
    trace = pd.concat(traces, ignore_index=True)
    trace.to_csv(TABLES / "traces.csv", index=False)
    policies = pd.DataFrame(maps)
    policies.to_csv(TABLES / "blackjack_policies.csv", index=False)
    wide = policies.pivot(
        index=["seed", "total", "dealer", "ace"], columns="method", values="hit"
    )
    wide.eq(wide.VI, axis="index").groupby("seed").mean().to_csv(
        TABLES / "agreement_with_vi.csv"
    )
    edges = {
        name: [e.tolist() for e in Grid(name).edges] for name in ["coarse", "fine"]
    }
    (TABLES / "bin_edges.json").write_text(json.dumps(edges, indent=2) + "\n")
    # Descriptive thresholds are for exploratory training windows.
    speed = []
    for (env, method, seed), group in trace[
        trace.selected & trace.train_return.notna()
    ].groupby(["env", "method", "seed"]):
        threshold = -0.1 if env == BJ else 100
        crossed = group[group.train_return >= threshold]
        speed.append(
            dict(
                env=env,
                method=method,
                seed=seed,
                threshold=threshold,
                steps=crossed.steps.iloc[0] if len(crossed) else np.nan,
            )
        )
    pd.DataFrame(speed).to_csv(TABLES / "first_training_threshold.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    summarize()
