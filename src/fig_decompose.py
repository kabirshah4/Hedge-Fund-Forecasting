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
parts = [("habit", "Habit (usual action)", "#0072B2"),
         ("public", "Public data (LightGBM)", "#E69F00"),
         ("direction", "Fund's direction known", "#252525"),
         ("selection", "Still wrong", "#D9D9D9")]

plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.35, 1.45))
fig.subplots_adjust(left=0.22, right=0.95, bottom=0.15, top=0.72)
for i, sample in enumerate(order):
    left = 0.0
    for key, _, color in parts:
        width = R.loc[sample, key]
        # Outlines would obscure the smallest known-direction increments.
        ax.barh(i, width, left=left, height=0.70, color=color, linewidth=0)
        if key in ("habit", "selection"):
            ax.text(left + width / 2, i, f"{width:.0f}%", ha="center", va="center",
                    color="white" if key == "habit" else "#222222")
        left += width
ax.set_yticks(range(len(order)), order)
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
ax.tick_params(length=0, pad=3)
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
ax.set_axisbelow(True)
# Matplotlib fills legend columns first. Read across in stack order.
legend_parts = [parts[i] for i in (0, 2, 1, 3)]
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c) for _, _, c in legend_parts],
           [label for _, label, _ in legend_parts], ncol=2, frameon=False,
           loc="upper center", bbox_to_anchor=(0.5, 1), handlelength=1.2,
           handletextpad=0.5, columnspacing=1.3, labelspacing=0.3, borderaxespad=0)
out = ROOT / "paper" / "figures" / "fig_decompose.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=300)
print("wrote", out)
