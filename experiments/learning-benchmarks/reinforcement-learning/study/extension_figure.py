import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from extension import OUT, ROOT


def plot():
    summary = pd.read_csv(OUT / "summary.csv")
    paired = pd.read_csv(OUT / "paired.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.7), layout="constrained")
    for ax, loss in zip(axes[:2], ["huber", "squared"]):
        zoom = ax.inset_axes([0.24, 0.31, 0.70, 0.43]) if loss == "huber" else None
        for method, color in [("DQN", "#245a80"), ("DoubleDQN", "#bb561f")]:
            d = summary[
                (summary.loss == loss)
                & (summary.method == method)
                & (summary.split == "development")
            ]
            x = d.steps / 1000
            style = "--" if method == "DoubleDQN" else "-"
            ax.plot(
                x, d["mean"], marker="o", linestyle=style, color=color, label=method
            )
            if zoom is not None:
                zoom.plot(x, d["mean"], marker=".", linestyle=style, color=color)
                zoom.fill_between(
                    x,
                    d["mean"] - d["std"],
                    d["mean"] + d["std"],
                    color=color,
                    alpha=0.12,
                )
            ax.fill_between(
                x, d["mean"] - d["std"], d["mean"] + d["std"], color=color, alpha=0.15
            )
        ax.set(
            xlabel="Training steps (thousands)",
            ylabel="Greedy return",
            title=loss.capitalize() + " loss",
            ylim=(0, 505),
        )
        if zoom is not None:
            zoom.set_title(
                f"Zoom · 100k mean {d['mean'].iloc[-1]:.2f} steps", fontsize=8
            )
            zoom.set_xticks([10, 50, 100])
            zoom.tick_params(labelsize=7)
            zoom.grid(axis="y", alpha=0.25)
    axes[0].legend()
    for i, loss in enumerate(["huber", "squared"]):
        d = paired[paired.loss == loss].double_minus_vanilla
        axes[2].scatter(
            [i + offset * 0.035 for offset in range(-2, 3)], d, color="#245a80"
        )
        axes[2].plot([i - 0.2, i + 0.2], [d.mean()] * 2, color="black")
    axes[2].axhline(0, color="gray", ls=":")
    axes[2].set(
        xticks=[0, 1],
        xticklabels=["Huber", "Squared"],
        xlim=(-0.5, 1.5),
        ylabel="Double DQN − DQN (steps)",
        title="Paired final returns",
    )
    fig.savefig(ROOT / "figures/cartpole_extended.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
