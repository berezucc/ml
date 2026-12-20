"""Benchmark policy iteration against the earlier reference implementation."""

import csv
import statistics
import time

import numpy as np
import planning as new
import reference_planning as old
from common import SEEDS, Grid


def benchmark():
    rows = []
    for grid, seeds in [("blackjack", [0]), ("coarse", SEEDS), ("fine", SEEDS)]:
        for seed in seeds:
            model = (
                new.blackjack()
                if grid == "blackjack"
                else new.cartpole(Grid(grid), seed)
            )
            for gamma, tol in new.CASES:
                elapsed = {"before": [], "after": []}
                expected, trace = old.solve(*model, "PI", gamma, tol)
                for rep in range(4):
                    order = [("before", old), ("after", new)]
                    for name, solver in order if rep % 2 == 0 else reversed(order):
                        start = time.perf_counter()
                        actual, steps = solver.solve(*model, "PI", gamma, tol)
                        elapsed[name].append(time.perf_counter() - start)
                        np.testing.assert_array_equal(actual, expected)
                        assert steps == trace
                rows.append(
                    [
                        grid,
                        seed,
                        gamma,
                        tol,
                        len(trace),
                        trace[-1][-1],
                        *[statistics.median(elapsed[k]) for k in ("before", "after")],
                    ]
                )
        a = np.array([r[-2:] for r in rows if r[0] == grid])
        print(grid, len(a), a.sum(axis=0), flush=True)
    with open("results/tables/pi_benchmark.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            "grid seed gamma tolerance improvements evaluation_sweeps original_seconds optimized_seconds".split()
        )
        w.writerows(rows)


if __name__ == "__main__":
    benchmark()
