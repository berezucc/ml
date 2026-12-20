from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from common import BJ, CP, INDEX, STATES, Grid, SEEDS, OUT, environment, evaluate

CASES = [(0.97, 1e-5), (0.9, 1e-5), (0.99, 1e-5), (0.97, 1e-3), (0.97, 1e-7)]
CARDS = tuple(range(1, 11)) + (10, 10, 10)


def draw(total, ace, card):
    total += card
    if card == 1 and total + 10 <= 21:
        total += 10
        ace = 1
    if total > 21 and ace:
        total -= 10
        ace = 0
    return total, ace


@lru_cache(None)
def dealer(total, ace):
    if total >= 17:
        return Counter({min(total, 22): 1.0})
    dist = Counter()
    for card in CARDS:
        for score, p in dealer(*draw(total, ace, card)).items():
            dist[score] += p / 13
    return dist


def blackjack():
    n = len(STATES)
    matrices = [np.zeros((n, n)) for _ in range(2)]
    rewards = np.zeros((2, n))
    for s, (total, up, ace) in enumerate(STATES):
        for d, p in dealer(*draw(0, 0, up)).items():
            rewards[0, s] += p * (1 if d > 21 else np.sign(total - d))
        for card in CARDS:
            t, a = draw(total, ace, card)
            if t > 21:
                rewards[1, s] -= 1 / 13
            else:
                matrices[1][s, INDEX[t, up, a]] += 1 / 13
    return [csr_matrix(m) for m in matrices], rewards


def cartpole(grid, seed):
    rng = np.random.default_rng(seed)
    indices = np.array(list(np.ndindex(grid.shape)))
    lo = np.stack([e[indices[:, k]] for k, e in enumerate(grid.edges)], axis=1)
    hi = np.stack([e[indices[:, k] + 1] for k, e in enumerate(grid.edges)], axis=1)
    samples = 32
    states = rng.uniform(lo[:, None, :], hi[:, None, :], size=(grid.size, samples, 4))
    x, v, t, w = states.transpose(2, 0, 1)
    matrices = []
    with environment(CP) as env:
        cp = env.unwrapped
        for action in range(2):
            sin, cos = np.sin(t), np.cos(t)
            force = (2 * action - 1) * cp.force_mag
            temp = (force + cp.polemass_length * w * w * sin) / cp.total_mass
            acc = (cp.gravity * sin - cos * temp) / (
                cp.length * (4 / 3 - cp.masspole * cos * cos / cp.total_mass)
            )
            nxt = [
                x + cp.tau * v,
                v + cp.tau * (temp - cp.polemass_length * acc * cos / cp.total_mass),
                t + cp.tau * w,
                w + cp.tau * acc,
            ]
            live = (abs(nxt[0]) <= cp.x_threshold) & (
                abs(nxt[2]) <= cp.theta_threshold_radians
            )
            # Match the float32 observation emitted by Gymnasium.
            bins = [
                np.searchsorted(e[1:-1], z.astype("float32"), side="right")
                for e, z in zip(grid.edges, nxt)
            ]
            cols = np.ravel_multi_index(bins, grid.shape)[live]
            rows = np.broadcast_to(np.arange(grid.size)[:, None], live.shape)[live]
            matrices.append(
                csr_matrix(
                    (np.full(cols.size, 1 / samples), (rows, cols)),
                    shape=(grid.size, grid.size),
                )
            )
    return matrices, np.ones((2, grid.size))


def solve(matrices, rewards, method, gamma, tol):
    value = np.zeros(rewards.shape[1])
    policy = np.zeros(len(value), int)
    steps = []
    sweeps = 0

    if method not in ("VI", "PI"):
        raise ValueError(f"Unknown planning method: {method}")
    if method == "PI":
        state = np.arange(len(value))
        transitions = vstack(matrices, format="csr")

    def values():
        return rewards + gamma * np.stack([m @ value for m in matrices])

    for outer in range(1, 10001):
        if method == "VI":
            q = values()
            sweeps += 1
            new = q.max(0)
            err = np.max(abs(new - value))
            value = new
            steps.append((outer, err, sweeps))
            if err < tol:
                return values().argmax(0), steps
        else:
            # Keep the chosen action fixed throughout this policy evaluation.
            policy_matrix = transitions[policy * len(state) + state]
            policy_reward = rewards[policy, state]
            while True:
                sweeps += 1
                new = policy_reward + gamma * (policy_matrix @ value)
                err = np.max(abs(new - value))
                value = new
                if err < tol:
                    break
            new = values().argmax(0)
            changes = np.count_nonzero(new != policy)
            steps.append((outer, changes, sweeps))
            policy = new
            if not changes:
                return policy, steps
    raise RuntimeError("Iteration cap reached")


def experiment(job):
    name, grid_name, model_seed = job
    grid = Grid(grid_name) if name == CP else None
    start = time.perf_counter()
    matrices, rewards = cartpole(grid, model_seed) if grid else blackjack()
    build = time.perf_counter() - start
    for m in matrices:
        assert np.all(m.data >= 0) and np.max(m.sum(axis=1)) <= 1 + 1e-10
    encode = grid.encode if grid else INDEX.__getitem__
    rows = []
    for method in ("VI", "PI"):
        for case, (gamma, tol) in enumerate(CASES):
            start = time.perf_counter()
            policy, trace = solve(matrices, rewards, method, gamma, tol)
            seconds = time.perf_counter() - start
            tag = f"{name}_{grid_name}_{method}_{model_seed}_{case}"
            np.save(OUT / (tag + ".npy"), policy)
            pd.DataFrame(trace, columns=["iteration", "diagnostic", "sweeps"]).to_csv(
                OUT / (tag + "_trace.csv"), index=False
            )
            for seed in [model_seed] if grid else SEEDS:
                score = evaluate(name, lambda x: policy[encode(x)], seed).mean()
                rows.append(
                    dict(
                        env=name,
                        grid=grid_name,
                        method=method,
                        seed=seed,
                        case=case,
                        gamma=gamma,
                        tol=tol,
                        dev=score,
                        tag=tag,
                        iterations=len(trace),
                        sweeps=trace[-1][2],
                        seconds=seconds,
                        model_seconds=build,
                    )
                )
    return rows


if __name__ == "__main__":
    jobs = [(BJ, "native", 0)] + [(CP, g, s) for g in ("coarse", "fine") for s in SEEDS]
    with ProcessPoolExecutor(5) as pool:
        pd.DataFrame([r for batch in pool.map(experiment, jobs) for r in batch]).to_csv(
            OUT / "planning.csv", index=False
        )
