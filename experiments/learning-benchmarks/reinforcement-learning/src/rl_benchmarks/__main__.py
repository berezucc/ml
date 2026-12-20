"""Check environment installation and seeded interaction; no agent is trained."""

import argparse
import json
import platform
import subprocess
import time
import tomllib
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym


def git_metadata(root: Path) -> dict:
    def read(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {"commit": read("rev-parse", "HEAD"), "dirty": bool(read("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_environment(settings: dict, seeds: list[int], episodes: int) -> list[dict]:
    options = {key: value for key, value in settings.items() if key != "id"}
    env = gym.make(settings["id"], **options)
    records = []
    try:
        for seed in seeds:
            # Seed once per run, then let independent episodes advance both RNGs.
            env.action_space.seed(seed)
            for episode in range(episodes):
                env.reset(seed=seed if episode == 0 else None)
                total_return = 0.0
                steps = 0
                started = time.perf_counter()
                while True:
                    _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                    total_return += float(reward)
                    steps += 1
                    if terminated or truncated:
                        break
                records.append({
                    "environment": settings["id"], "seed": seed, "episode": episode,
                    "return": total_return, "steps": steps,
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "wall_seconds": time.perf_counter() - started,
                })
    finally:
        env.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/starter.toml"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    config_text = config_path.read_text()
    config = tomllib.loads(config_text)
    seeds = config["seeds"]
    episodes = config["smoke"]["episodes_per_seed"]
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        parser.error("seeds must be a nonempty list of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        parser.error("seeds must be distinct")
    if type(episodes) is not int or episodes < 1:
        parser.error("episodes_per_seed must be a positive integer")

    root = Path(__file__).resolve().parents[2]
    output = Path(config["smoke"]["output"])
    if not output.is_absolute():
        output = root / output
    revision = git_metadata(root)
    started = time.perf_counter()
    records = []
    for name in ("blackjack", "cartpole"):
        records.extend(run_environment(config[name], seeds, episodes))
    payload = {
        "purpose": "Random-action installation check; not training or policy evaluation",
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in ("gymnasium", "numpy", "matplotlib", "pandas")},
        "git": revision, "config_path": str(config_path), "config_toml": config_text,
        "config": config, "wall_seconds": time.perf_counter() - started, "episodes": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Checked {len(records)} episodes across two environments; wrote {output}")


if __name__ == "__main__":
    main()
