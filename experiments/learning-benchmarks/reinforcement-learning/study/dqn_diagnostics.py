import numpy as np
import pandas as pd
from common import ROOT, CP, SEEDS, environment
from dqn_replication import OUT, METHODS, LOSSES


def probe():
    rng = np.random.default_rng(421)
    observations = []
    with environment(CP) as env:
        obs, _ = env.reset(seed=801000)
        for _ in range(10000):
            action = int(rng.integers(2))
            nxt, r, end, cut, _ = env.step(action)
            observations.append((obs, action, nxt, end))
            obs = env.reset()[0] if end or cut else nxt
    scale = np.array([2.4, 2, 0.21, 2])
    x, act, nxt, end = map(np.asarray, zip(*observations))
    rows = []
    for seed in SEEDS:
        for method in METHODS:
            for loss in LOSSES:
                weights = np.load(ROOT / f"results/extended/{loss}/{method}_{seed}.npz")

                def predict(states):
                    return (
                        np.maximum(0, (states / scale) @ weights["p0"] + weights["p1"])
                        @ weights["p2"]
                        + weights["p3"]
                    )

                q = predict(x)
                # At physical failure the TD target is exactly the observed reward, +1.
                terminal_error = q[end, act[end]] - 1
                rows.append(
                    dict(
                        seed=seed,
                        method=method,
                        loss=loss,
                        terminal_transitions=sum(end),
                        median_abs_terminal_error=np.median(abs(terminal_error)),
                        terminal_fraction_over_huber_threshold=np.mean(
                            abs(terminal_error) > 1
                        ),
                        median_max_q=np.median(q.max(1)),
                        fraction_max_q_above_100=np.mean(q.max(1) > 100 + 1e-8),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "value_probe.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    probe()
