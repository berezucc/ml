from pathlib import Path
import tomllib
import gymnasium as gym
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "study"
OUT.mkdir(parents=True, exist_ok=True)
CFG = tomllib.loads((ROOT / "configs/starter.toml").read_text())
SEEDS = CFG["seeds"]
BJ = CFG["blackjack"]["id"]
CP = CFG["cartpole"]["id"]
if (BJ, CP) != ("Blackjack-v1", "CartPole-v1") or any(
    CFG["blackjack"][key] is not False for key in ("sab", "natural")
):
    raise ValueError(
        "The planning models require Blackjack-v1 with sab=false and natural=false, and CartPole-v1."
    )
HANDS = [(total, ace) for ace in (0, 1) for total in range(12 if ace else 4, 22)]
STATES = [(total, dealer, ace) for total, ace in HANDS for dealer in range(1, 11)]
INDEX = {s: i for i, s in enumerate(STATES)}


def environment(name):
    return gym.make(name, **({"sab": False, "natural": False} if name == BJ else {}))


class Grid:
    def __init__(self, name):
        cfg = CFG["discretization"]
        self.shape = tuple(cfg[name + "_bins"])
        self.edges = [
            np.linspace(a, b, n + 1)
            for a, b, n in zip(cfg["lower"], cfg["upper"], self.shape)
        ]
        self.size = int(np.prod(self.shape))

    def encode(self, observation):
        from bisect import bisect_right

        state = 0
        for x, edges, n in zip(observation, self.edges, self.shape):
            state = state * n + min(n - 1, max(0, bisect_right(edges, x) - 1))
        return state


def evaluate(name, policy, seed, final=False):
    episodes = 1000 if name == BJ else 30
    returns = []
    with environment(name) as env:
        for i in range(episodes):
            obs, _ = env.reset(
                seed=seed + (20000 if final else 10000) if i == 0 else None
            )
            total = 0
            while True:
                obs, r, term, trunc, _ = env.step(int(policy(obs)))
                total += r
                if term or trunc:
                    break
            returns.append(total)
    return np.asarray(returns)
