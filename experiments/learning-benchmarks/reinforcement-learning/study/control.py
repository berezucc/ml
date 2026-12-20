from concurrent.futures import ProcessPoolExecutor
from itertools import product
import time
import numpy as np
import pandas as pd
from common import BJ, CP, INDEX, Grid, SEEDS, OUT, environment, evaluate

CASES = [(0.2, 0.6), (0.05, 0.6), (0.5, 0.6), (0.2, 0.25), (0.2, 1.0)]


def train(job, *, budget=None, out=OUT, evaluate_dev=True, encoder=None):
    name, grid, method, seed, case = job
    alpha, horizon = CASES[case]
    tag = f"{name}_{grid}_{method}_{seed}_{case}"
    if name == CP and encoder is None:
        encoder = Grid(grid)
    encode = encoder.encode if encoder else INDEX.__getitem__
    q = np.zeros((encoder.size if encoder else len(INDEX), 2))
    rng = np.random.default_rng(seed)
    if budget is None:
        budget = 5000 if name == BJ else 10000

    def choose(s, eps):
        if rng.random() < eps:
            return int(rng.integers(2))
        return int(q[s, 1] > q[s, 0])

    steps = episodes = progress = 0
    returns = []
    errors = []
    changes = []
    trace = []
    start = time.perf_counter()
    with environment(name) as env:
        while progress < budget:
            obs, _ = env.reset(seed=seed if steps == 0 else None)
            s = encode(obs)
            total = 0
            epsilon = max(0.05, 1 - 0.95 * progress / (budget * horizon))
            a = choose(s, epsilon)
            while progress < budget:
                nxt, r, end, cut, _ = env.step(a)
                steps += 1
                total += r
                progress = episodes + int(end or cut) if name == BJ else steps
                eps = max(0.05, 1 - 0.95 * progress / (budget * horizon))
                value = 0
                if not end:
                    ns = encode(nxt)
                    na = choose(ns, eps)
                    value = q[ns, na] if method == "SARSA" else max(q[ns])
                delta = r + 0.97 * value - q[s, a]
                q[s, a] += alpha * delta
                errors.append(abs(delta))
                changes.append(abs(alpha * delta))
                if end or cut:
                    episodes += 1
                    returns.append(total)
                if (
                    progress
                    and progress % (budget // 10) == 0
                    and (name == CP or end or cut)
                ):
                    trace.append(
                        [
                            progress,
                            steps,
                            episodes,
                            np.mean(returns),
                            np.std(returns),
                            np.mean(errors),
                            np.mean(changes),
                        ]
                    )
                    returns.clear()
                    errors.clear()
                    changes.clear()
                if end or cut:
                    break
                s, a = ns, na
    seconds = time.perf_counter() - start
    policy = q.argmax(1)
    np.save(out / (tag + ".npy"), policy)
    pd.DataFrame(
        trace,
        columns=[
            "budget",
            "steps",
            "episodes",
            "train_return",
            "return_sd",
            "abs_td",
            "abs_dq",
        ],
    ).to_csv(out / (tag + "_trace.csv"), index=False)
    dev = (
        evaluate(name, lambda obs: policy[encode(obs)], seed).mean()
        if evaluate_dev
        else None
    )
    return dict(
        env=name,
        grid=grid,
        method=method,
        seed=seed,
        case=case,
        alpha=alpha,
        horizon=horizon,
        dev=dev,
        steps=steps,
        episodes=episodes,
        seconds=seconds,
        tag=tag,
    )


if __name__ == "__main__":
    jobs = [
        (env, grid, m, s, c)
        for env, grid in [(BJ, "native"), (CP, "coarse"), (CP, "fine")]
        for m, s, c in product(["SARSA", "Q"], SEEDS, range(len(CASES)))
    ]
    with ProcessPoolExecutor(5) as pool:
        pd.DataFrame(pool.map(train, jobs)).to_csv(OUT / "control.csv", index=False)
