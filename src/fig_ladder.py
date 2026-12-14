"""Figure 1: mean per-fund accuracy of the successive models in Table 2
(pooled majority, fund majority, then adding information sets), for the
Form ADV and hand-picked hedge funds, with 95% CIs of each gain over the fund majority.
From experiments*/framework_baselines.csv. Writes paper/figures/fig_ladder.pdf."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
steps = [("global majority", "Pooled\nmajority"),
         ("fund majority (paper baseline)", "Fund\nmajority"),
         ("L1 + fund-level", "+Fund\nlevel"),
         ("L2a + lagged actions", "+Past\nactions"),
         ("L2 + position history", "+Weight,\nrank, age"),
         ("L3 + stock characteristics (main)", "+Stock\nchars"),
         ("L4 + realized direction (diagnostic)", "+Realized\ndirection*")]
series = [("experiments_adv", "Form ADV", "#0072B2", "o"),
          ("experiments", "Hand-picked", "#E69F00", "D")]

plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.35, 1.35))
fig.subplots_adjust(left=0.11, right=0.98, bottom=0.24, top=0.84)
x = range(len(steps))
for d, name, color, mk in series:
    F = pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model")
    B = F["fund_acc"]
    y = [B[k] for k, _ in steps]
    base = B["fund majority (paper baseline)"]
    off = {"Form ADV": -0.09, "Hand-picked": 0.09}[name]
    lo = [y[i] - (base + F.loc[k, "gain_lo"]) for i, (k, _) in enumerate(steps)]
    hi = [(base + F.loc[k, "gain_hi"]) - y[i] for i, (k, _) in enumerate(steps)]
    ax.errorbar([i + off for i in x], y, yerr=[lo, hi], fmt="none", ecolor=color, elinewidth=0.7, capsize=0, alpha=0.8)
    ax.plot(x, y, color=color, linewidth=1.5, marker=mk, markersize=4,
            markeredgecolor="white", markeredgewidth=0.6, label=name)
ax.axvspan(len(steps) - 1.5, len(steps) - 0.5, color="#EEEEEE", zorder=0, linewidth=0)
ax.set_xticks(list(x), [lab for _, lab in steps])
ax.set_xlim(-0.4, len(steps) - 0.5)
ax.set_ylim(53, 67)
ax.set_yticks([55, 60, 65], ["55", "60", "65%"])
ax.tick_params(length=0, pad=2)
ax.tick_params(axis="x", labelsize=5.8)
ax.spines[:].set_visible(False)
ax.grid(axis="y", color="#DDDDDD", linewidth=0.4)
ax.set_axisbelow(True)
fig.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
           handlelength=1.6, columnspacing=1.5, borderaxespad=0)
out = ROOT / "paper" / "figures" / "fig_ladder.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=300)
print("wrote", out)
