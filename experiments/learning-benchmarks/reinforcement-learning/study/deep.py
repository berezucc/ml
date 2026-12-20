import time
import numpy as np
import pandas as pd
from common import CP, OUT, SEEDS, environment, evaluate


def train(seed, double, *, budget=10000, loss="huber", out=OUT, checkpoint=None):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    params = [
        rng.normal(0, np.sqrt(2 / 4), (4, 48)),
        np.zeros(48),
        rng.normal(0, 0.05, (48, 2)),
        np.zeros(2),
    ]
    target = [p.copy() for p in params]
    moment = [np.zeros_like(p) for p in params]
    variance = [np.zeros_like(p) for p in params]
    scale = np.array([2.4, 2.0, 0.21, 2.0])

    def forward(x, p):
        h = np.maximum(x @ p[0] + p[1], 0)
        return h, h @ p[2] + p[3]

    def greedy(obs):
        return forward(obs / scale, params)[1].argmax()

    capacity = 10000
    states = np.empty((capacity, 4))
    successors = np.empty_like(states)
    actions = np.empty(capacity, int)
    rewards = np.empty(capacity)
    alive = np.empty(capacity)
    trace = []
    completed = []
    errors = []
    episode_return = updates = 0
    with environment(CP) as env:
        obs, _ = env.reset(seed=seed)
        for step in range(1, budget + 1):
            epsilon = max(0.05, 1 - 0.95 * step / 6000)
            action = (
                int(rng.integers(2)) if rng.random() < epsilon else int(greedy(obs))
            )
            nxt, r, end, cut, _ = env.step(action)
            j = (step - 1) % capacity
            states[j], successors[j], actions[j], rewards[j], alive[j] = (
                obs / scale,
                nxt / scale,
                action,
                r,
                1 - end,
            )
            episode_return += r
            obs = nxt
            if end or cut:
                completed.append(episode_return)
                episode_return = 0
                obs, _ = env.reset()
            if step >= 256 and step % 4 == 0:
                idx = rng.integers(min(step, capacity), size=64)
                h, q = forward(states[idx], params)
                _, tq = forward(successors[idx], target)
                best = (
                    forward(successors[idx], params)[1].argmax(1)
                    if double
                    else tq.argmax(1)
                )
                rows = np.arange(64)
                y = rewards[idx] + 0.99 * alive[idx] * tq[rows, best]
                error = q[rows, actions[idx]] - y
                errors.append(np.abs(error).mean())
                dq = np.zeros_like(q)
                dq[rows, actions[idx]] = (
                    np.clip(error, -1, 1) if loss == "huber" else error
                ) / 64
                dh = (dq @ params[2].T) * (h > 0)
                grads = [states[idx].T @ dh, dh.sum(0), h.T @ dq, dq.sum(0)]
                updates += 1
                for k, g in enumerate(grads):
                    moment[k] = 0.9 * moment[k] + 0.1 * g
                    variance[k] = 0.999 * variance[k] + 0.001 * g * g
                    params[k] -= (
                        0.001
                        * (moment[k] / (1 - 0.9**updates))
                        / (np.sqrt(variance[k] / (1 - 0.999**updates)) + 1e-8)
                    )
            if step % 250 == 0:
                target = [p.copy() for p in params]
            if checkpoint and step in (10000, 25000, 50000, 100000):
                checkpoint(step, greedy)
            if step % 1000 == 0:
                trace.append(
                    [step, np.mean(completed), np.std(completed), np.mean(errors)]
                )
                completed.clear()
                errors.clear()
    seconds = time.perf_counter() - start
    tag = ("DoubleDQN" if double else "DQN") + "_" + str(seed)
    np.savez(out / (tag + ".npz"), **{"p" + str(i): p for i, p in enumerate(params)})
    pd.DataFrame(
        trace, columns=["steps", "train_return", "return_sd", "abs_td"]
    ).to_csv(out / (tag + "_trace.csv"), index=False)
    if checkpoint:
        return seconds
    scores = evaluate(CP, greedy, seed, True)
    pd.DataFrame({"return": scores}).to_csv(out / (tag + "_eval.csv"), index=False)
    return dict(
        method=tag.split("_")[0],
        seed=seed,
        score=scores.mean(),
        seconds=seconds,
        steps=budget,
    )


if __name__ == "__main__":
    pd.DataFrame([train(seed, d) for seed in SEEDS for d in (False, True)]).to_csv(
        OUT / "deep.csv", index=False
    )
