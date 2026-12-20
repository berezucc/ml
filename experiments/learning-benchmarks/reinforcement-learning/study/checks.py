import numpy as np
import pandas as pd
from common import CP, OUT, ROOT, SEEDS, Grid, environment, evaluate, INDEX
from planning import blackjack, cartpole, solve


def check_models():
    matrices, rewards = blackjack()
    assert not matrices[0].nnz
    assert np.allclose(np.asarray(matrices[1].sum(1)).ravel(), 1 + rewards[1])
    vi, _ = solve(matrices, rewards, "VI", 0.97, 1e-9)
    pi, _ = solve(matrices, rewards, "PI", 0.97, 1e-9)
    assert np.array_equal(vi, pi)
    assert vi[INDEX[20, 6, 0]] == 0 and vi[INDEX[5, 6, 0]] == 1
    grid = Grid("coarse")
    matrices, _ = cartpole(grid, 11)
    coords = np.array(list(np.ndindex(grid.shape)))
    lo = np.stack([e[coords[:, i]] for i, e in enumerate(grid.edges)], axis=1)
    hi = np.stack([e[coords[:, i] + 1] for i, e in enumerate(grid.edges)], axis=1)
    points = np.random.default_rng(11).uniform(
        lo[:, None, :], hi[:, None, :], (grid.size, 32, 4)
    )
    with environment(CP) as env:
        for action in (0, 1):
            for i in range(0, grid.size, 13):
                counts = np.zeros(grid.size)
                for state in points[i]:
                    env.reset()
                    env.unwrapped.state = state.copy()
                    obs, reward, end, _, _ = env.step(action)
                    assert reward == 1
                    if not end:
                        counts[grid.encode(obs)] += 1
                np.testing.assert_allclose(
                    matrices[action].getrow(i).toarray()[0], counts / 32
                )


def check_deep():
    rows = []
    for method in ["DQN", "DoubleDQN"]:
        for seed in SEEDS:
            f = np.load(OUT / f"{method}_{seed}.npz")
            weights = [f[f"p{i}"] for i in range(4)]
            actions = []

            def greedy(obs):
                x = obs / np.array([2.4, 2, 0.21, 2])
                q = np.maximum(x @ weights[0] + weights[1], 0) @ weights[2] + weights[3]
                action = q.argmax()
                actions.append(action)
                return action

            scores = evaluate(CP, greedy, seed, True)
            np.testing.assert_array_equal(
                scores, pd.read_csv(OUT / f"{method}_{seed}_eval.csv")["return"]
            )
            rows.append(
                dict(
                    method=method,
                    seed=seed,
                    right_fraction=np.mean(actions),
                    episodes=len(scores),
                    mean=scores.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "results/tables/deep_behavior.csv", index=False)


if __name__ == "__main__":
    check_models()
    check_deep()
    print(
        "Blackjack policies and probability mass, sampled Gymnasium CartPole transitions, and checkpoint replay passed."
    )
