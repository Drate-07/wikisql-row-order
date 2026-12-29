"""Draw figures/wikisql_phase_accuracy.png and print the 95% ranges.

Needs numpy, pandas and matplotlib. The ranges come from a bootstrap over the validation tables.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (42, 123, 456)
SETS = {
    "first": ("first_rows_seed{}", "#C2571A", "o", "Trained on first 5,000 rows", -0.17),
    "random": ("random_sample42_seed{}", "#1F5FA8", "s", "Trained on 5,000 random rows", 0.17),
}
files = {(k, s): pd.read_csv(ROOT / "results" / f"{v[0].format(s)}.csv", encoding="utf-8-sig")
         for k, v in SETS.items() for s in SEEDS}
info = files["first", 42]
row = info["row"].to_numpy()
parts = [
    ("Paper's test:\nfirst 500\n(phase 1)", row < 500),
    ("All phase 1\n(n = 2,421)", row < 2421),
    ("All phase 2\n(n = 6,000)", row >= 2421),
    ("Full validation\n(n = 8,421)", row >= 0),
]
table = info["table_id"].astype("category").cat.codes.to_numpy()
k = table.max() + 1
rng = np.random.default_rng(0)
weights = np.array([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(3000)])


def bootstrap(values, keep):
    right = np.bincount(table[keep], weights=values[keep], minlength=k)
    total = np.bincount(table[keep], minlength=k)
    return 100 * (weights @ right) / (weights @ total)


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
draws = {}
for kind, (_, color, marker, label, dx) in SETS.items():
    exact = {s: files[kind, s]["exact"].to_numpy(float) for s in SEEDS}
    mean = np.mean(list(exact.values()), axis=0)
    for x, (name, keep) in enumerate(parts):
        value = 100 * mean[keep].mean()
        draws[kind, x] = bootstrap(mean, keep)
        low, high = np.percentile(draws[kind, x], [2.5, 97.5])
        print(f"{name.splitlines()[0]:<16} {label:<30} {value:.1f}  95% {low:.1f} to {high:.1f}")
        ax.errorbar(x + dx, value, yerr=[[value - low], [high - value]], fmt=marker, ms=8, color=color,
                    capsize=4, lw=1.6, label=label if x == 0 else None, zorder=3)
        ax.scatter([x + dx - 0.1] * 3, [100 * exact[s][keep].mean() for s in SEEDS], s=9, color=color,
                   alpha=0.55, lw=0, zorder=2)
        ax.text(x + dx + 0.05, value + 0.2, f"{value:.0f}%", color=color, va="bottom")
for x, (name, _) in enumerate(parts):
    low, high = np.percentile(draws["random", x] - draws["first", x], [2.5, 97.5])
    print(f"{name.splitlines()[0]:<16} random minus first: 95% {low:.1f} to {high:.1f}")
ax.set_xticks(range(4), [name for name, _ in parts])
ax.set_xlim(-0.45, 3.6)
ax.set_ylim(30, 70)
ax.set_yticks(range(30, 71, 10), [f"{y}%" for y in range(30, 71, 10)])
ax.set_ylabel("Exact-match accuracy")
ax.grid(axis="y", color="#DDDDDD", lw=0.6)
ax.set_axisbelow(True)
ax.set_title("Training on WikiSQL's first rows lowers accuracy on phase 2", loc="left", fontsize=11)
ax.legend(loc="upper right", frameon=False)
fig.savefig(ROOT / "figures" / "wikisql_phase_accuracy.png", dpi=300)
