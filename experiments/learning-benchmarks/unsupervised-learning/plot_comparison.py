from pathlib import Path
import csv
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
conditions = [
    ("part4", "PCA", "PCA"),
    ("part4", "ICA", "ICA"),
    ("part4", "RP", "RP"),
    ("part5", "K-Means", "+ K-Means"),
    ("part5", "GMM", "+ GMM"),
]
runs = {}
for part in ("part4", "part5"):
    with (root / "results" / part / "paired_changes.csv").open() as source:
        runs[part] = list(csv.DictReader(source))

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8})
fig, ax = plt.subplots(figsize=(3.5, 2.65), layout="constrained")
ax.axvline(0, color="0.4", linewidth=0.8, linestyle="--", zorder=1)
ax.axhline(2.5, color="0.85", linewidth=0.6)
for position, (part, name, label) in enumerate(conditions):
    selected = sorted(
        (row for row in runs[part] if row["representation"] == name),
        key=lambda row: (int(row["fold"]), int(row["seed"])),
    )
    pairs = {(int(row["fold"]), int(row["seed"])) for row in selected}
    expected = {(fold, seed) for fold in (1, 2, 3) for seed in (44, 45, 46)}
    assert len(selected) == 9 and pairs == expected
    changes = [100 * float(row["delta_test_macro_f1"]) for row in selected]
    offsets = [position + (index - 4) * 0.045 for index in range(9)]
    colour = "#31688e" if part == "part4" else "#b66127"
    ax.scatter(changes, offsets, s=18, color=colour, alpha=0.8,
               linewidths=0, zorder=2, label="Paired fit" if position == 0 else None)
    ax.scatter(mean(changes), position, marker="D", s=28, color="black",
               edgecolors="white", linewidths=0.5, zorder=3,
               label="Mean" if position == 0 else None)
    print(f"{label}: mean {mean(changes):+.3f} pp; {sum(x > 0 for x in changes)}/9 positive")

ax.set_yticks(range(len(conditions)), [label for _, _, label in conditions])
ax.set_ylim(5.05, -0.6)
ax.set_xlim(-3.8, 1.6)
ax.set_xlabel("Change in test Macro-F1 (percentage points)")
ax.set_xticks([-3, -2, -1, 0, 1])
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
output = root / "figures" / "comparison"
output.mkdir(parents=True, exist_ok=True)
fig.savefig(output / "paired_macro_f1.png", dpi=300)
plt.close(fig)
