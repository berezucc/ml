import json
import pandas as pd
from common import ROOT, CP, SEEDS, Grid
from planning import cartpole
import numpy as np


def tables():
    dest = ROOT / "results/tables"
    sweep = pd.read_csv(dest / "sensitivity.csv")
    winners = pd.read_csv(dest / "per_seed.csv")
    keys = ["env", "grid", "method", "case"]
    chosen = winners[winners.selected][keys].drop_duplicates().merge(sweep, on=keys)
    chosen.to_csv(dest / "selected_settings.csv", index=False)
    baseline = sweep[(sweep.env == CP) & (sweep.case == 0)]
    baseline.to_csv(dest / "matched_grid_comparison.csv", index=False)
    memory = []
    for name in ("coarse", "fine"):
        grid = Grid(name)
        for seed in SEEDS:
            matrices, _ = cartpole(grid, seed)
            memory.append(
                dict(
                    grid=name,
                    seed=seed,
                    states=grid.size,
                    q_table_bytes=np.zeros((grid.size, 2), dtype=np.float64).nbytes,
                    live_transition_csr_bytes=sum(
                        m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
                        for m in matrices
                    ),
                    mean_distinct_live_successors=sum(m.nnz for m in matrices)
                    / (2 * grid.size),
                )
            )
    pd.DataFrame(memory).to_csv(dest / "grid_storage.csv", index=False)

    trace = pd.read_csv(dest / "traces.csv")
    ctrl = trace[trace.selected & trace.train_return.notna()]
    last = ctrl.groupby(["env", "method", "seed"]).tail(1)
    cols = ["train_return", "return_sd", "abs_td", "abs_dq"]
    last.groupby(["env", "method"])[cols].agg(["mean", "std"]).to_csv(
        dest / "final_window.csv"
    )
    smoke = json.loads((ROOT / "results/smoke.json").read_text())
    pd.DataFrame(smoke["episodes"]).groupby("environment").agg(
        episodes=("return", "size"),
        mean_return=("return", "mean"),
        min_steps=("steps", "min"),
        mean_steps=("steps", "mean"),
        max_steps=("steps", "max"),
        terminated=("terminated", "sum"),
        truncated=("truncated", "sum"),
    ).to_csv(dest / "environment_check.csv")
    summary = pd.read_csv(dest / "performance.csv")
    assert len(winners[winners.selected]) == 50
    assert summary.seeds.eq(5).all() and len(sweep) == 60
    for method in ("VI", "PI"):
        assert len(sweep[(sweep.method == method) & (sweep.env == CP)]) == 10


if __name__ == "__main__":
    tables()
