import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import ROOT, BJ, CP

T = ROOT / "results/tables"
F = ROOT / "figures"
COLORS = ["#21658c", "#c05b19", "#328167", "#875b90"]


def band(ax, df, x, y, label, color):
    stats = df.groupby(x)[y].agg(["mean", "std"])
    ax.plot(stats.index, stats["mean"], label=label, color=color)
    ax.fill_between(
        stats.index,
        stats["mean"] - stats["std"],
        stats["mean"] + stats["std"],
        alpha=0.15,
        color=color,
    )


def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / (name + ".png"), dpi=165, bbox_inches="tight")
    plt.close(fig)


def figures():
    trace = pd.read_csv(T / "traces.csv")
    tr = trace[trace.selected]
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
    for axes_row, env in zip(axes, (BJ, CP)):
        for ax, m in zip(axes_row, ("VI", "PI")):
            d = tr[(tr.env == env) & (tr.method == m)]
            for i, (_, run) in enumerate(d.groupby("seed")):
                ax.plot(run.iteration, run.diagnostic, color=COLORS[i % 4], alpha=0.65)
                if env == BJ:
                    break
            ax.set_title(f"{env} · {m} · {d.grid.iloc[0]}")
            ax.set_xlabel("Sweep" if m == "VI" else "Improvement iteration")
            ax.set_ylabel("Maximum |ΔV|" if m == "VI" else "Changed actions")
            if m == "VI":
                ax.set_yscale("symlog", linthresh=1e-7)
                ax.axhline(1e-5, color="gray", ls=":")
    save(fig, "planning")
    for y, title, file in [
        ("train_return", "Training return", "learning"),
        ("abs_td", "Mean absolute TD error", "td_error"),
        ("return_sd", "Within-window return SD", "return_variation"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
        for axes_row, env in zip(axes, (BJ, CP)):
            for j, (ax, m) in enumerate(zip(axes_row, ("SARSA", "Q"))):
                d = tr[(tr.env == env) & (tr.method == m)]
                band(ax, d, "budget", y, m, COLORS[j])
                ax.set(
                    title=f"{env} · {m} · {d.grid.iloc[0]}",
                    xlabel="Training episodes" if env == BJ else "Training steps",
                    ylabel=title,
                )
        save(fig, file)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for i, m in enumerate(("DQN", "DoubleDQN", "SARSA", "Q")):
        d = tr[(tr.env == CP) & (tr.method == m)]
        band(axes[0], d, "steps", "train_return", m, COLORS[i])
        if i < 2:
            band(axes[1], d, "steps", "abs_td", m, COLORS[i])
    for ax, label in zip(axes, ("Training return", "Mean absolute TD error")):
        ax.set(xlabel="Training steps", ylabel=label)
        ax.legend(fontsize=8)
    save(fig, "deep")
    p = pd.read_csv(T / "blackjack_policies.csv")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.8), layout="constrained")
    for ace, row in enumerate(axes):
        for ax, m in zip(row, ["VI", "PI", "SARSA", "Q"]):
            d = p[(p.ace == ace) & (p.method == m)].pivot_table(
                index="total", columns="dealer", values="hit"
            )
            img = ax.imshow(
                d.values,
                origin="lower",
                aspect="auto",
                vmin=0,
                vmax=1,
                cmap="cividis",
                extent=[0.5, 10.5, d.index.min() - 0.5, 21.5],
            )
            ax.set(
                title=f"{m} · " + ("usable ace" if ace else "hard hand"),
                xlabel="Dealer up-card",
                ylabel="Player sum",
                xticks=[1, 5, 10],
            )
    fig.colorbar(img, ax=axes, label="Fraction of seeds choosing hit", shrink=0.75)
    fig.savefig(F / "blackjack_policies.png", dpi=165)
    plt.close(fig)
    perf = pd.read_csv(T / "performance.csv")
    fig, ax = plt.subplots(figsize=(6, 3.3))
    for j, g in enumerate(["coarse", "fine"]):
        d = (
            perf[(perf.env == CP) & (perf.grid == g)]
            .set_index("method")
            .loc[["PI", "VI", "SARSA", "Q"]]
        )
        x = np.arange(4) + (j - 0.5) * 0.35
        ax.bar(x, d["mean"], 0.35, yerr=d.sd, capsize=3, color=COLORS[j], label=g)
    ax.set(
        xticks=np.arange(4),
        xticklabels=["PI", "VI", "SARSA", "Q"],
        ylabel="Greedy evaluation return",
    )
    ax.legend()
    save(fig, "cartpole_grids")


if __name__ == "__main__":
    figures()
