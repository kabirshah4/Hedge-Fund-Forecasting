"""Figure: per-fund decomposition of trade-direction accuracy (mean over
funds, test period) into habit, public-data model gain, known-direction gain
and the unexplained remainder (stock selection). From experiments/decompose.csv.
Writes paper/figures/fig_decompose.pdf."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = pd.read_csv(ROOT / "experiments" / "decompose.csv").pivot(index="sample", columns="part", values="mean")
order = ["long-only", "Form ADV", "hand-picked"]  # top to bottom: hand-picked first
parts = [("habit", "Habit (fund's usual action)", "#257de0"),
         ("public", "+ public data (LightGBM)", "#f47230"),
         ("direction", "+ fund's direction known", "#00b894"),
         ("selection", "Still wrong (mostly which stocks)", "#c9ced6")]
INK, MUTED = "#1f2328", "#59636e"

plt.rcParams.update({"font.size": 7, "font.family": "sans-serif"})
fig, ax = plt.subplots(figsize=(3.35, 1.45))
for i, s in enumerate(order):
    left = 0.0
    for key, _, col in parts:
        w = R.loc[s, key]
        ax.barh(i, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.2)
        if key in ("habit", "selection"):
            ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if key == "habit" else INK)
        left += w
ax.set_yticks(range(len(order)), order, color=INK)
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], color=MUTED)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.xaxis.grid(True, color="#e6e8eb", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts], [l for _, l, _ in parts],
          ncol=2, fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.42, 1.0),
          handlelength=1, columnspacing=1, labelcolor=INK)
fig.tight_layout(pad=0.2)
out = ROOT / "paper" / "figures" / "fig_decompose.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=300)
print("wrote", out)
