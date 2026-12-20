import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from dqn_replication import OUT, ROOT


def plot():
    frame = pd.read_csv(OUT / "seeds.csv").query("fresh")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained", sharey=True)
    for loss, ax in zip(["huber", "squared"], axes):
        d = frame[frame.loss == loss].pivot(
            index="seed", columns="method", values="score"
        )
        for _, row in d.iterrows():
            ax.plot(
                [0, 1],
                [row.DQN, row.DoubleDQN],
                color="#496a80",
                alpha=0.45,
                marker=".",
                lw=1,
            )
        means = d[["DQN", "DoubleDQN"]].mean()
        ax.plot(
            [0, 1],
            means,
            color="#bc5618",
            lw=3,
            marker="o",
            label="Mean across seeds",
        )
        ax.set(
            xlim=(-0.2, 1.2),
            ylim=(0, 515),
            xticks=[0, 1],
            xticklabels=["DQN", "Double DQN"],
            title=loss.capitalize() + " loss",
        )
        if loss == "huber":
            zoom = ax.inset_axes([0.20, 0.30, 0.64, 0.46])
            for _, row in d.iterrows():
                zoom.plot([0, 1], [row.DQN, row.DoubleDQN], color="#496a80", alpha=0.35)
            zoom.plot([0, 1], means, "o-", color="#bc5618")
            low, high = d.min().min(), d.max().max()
            zoom.set(xlim=(-0.2, 1.2), ylim=(low - 0.04, high + 0.04), xticks=[])
            zoom.set_title(f"Zoom · both means {means.iloc[0]:.2f} steps", fontsize=8)
            zoom.tick_params(labelsize=7)
            zoom.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean episode length (100 shared starts)")
    axes[0].legend(fontsize=8)
    fig.savefig(ROOT / "figures/dqn_replication.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
