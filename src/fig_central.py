"""Figure 1 (central): A) what each information set adds, same LightGBM, five populations (ladder.csv,
ladder_nested.csv); B) persistence of per-fund gains across test halves before and after netting out
mechanics (persistence.csv). 95% fund-bootstrap CIs. Writes paper/figures/fig_central.pdf."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POPS = [("Form ADV hedge funds", "HF, Form ADV"), ("hand-picked hedge funds", "HF, hand-picked"), ("long-only managers", "Long-only"),
        ("N-PORT funds", "N-PORT funds"), ("N-PORT fund families", "N-PORT families")]
L = pd.read_csv(ROOT / "experiments" / "ladder.csv"); L = L[L.window == "main"]
N = pd.read_csv(ROOT / "experiments" / "ladder_nested.csv").set_index("population")
P = pd.read_csv(ROOT / "experiments" / "persistence.csv")
COL = ["#0072B2", "#E69F00", "#009E73"]
plt.rcParams.update({"font.size": 6.5, "font.family": "sans-serif", "pdf.fonttype": 42, "axes.linewidth": 0.5})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.25, 1]})
fig.subplots_adjust(left=0.115, right=0.985, bottom=0.17, top=0.74, wspace=0.5)
y = np.arange(len(POPS))[::-1]; h = 0.26
steps = [("H - ID", "Past actions"), ("M - H", "+ Mechanics"), ("nested", "+ All other features")]
for j, (st, lab) in enumerate(steps):
    for i, (pop, _) in enumerate(POPS):
        if st == "nested":
            v, lo, hi = N.loc[pop, ["extra", "lo", "hi"]]
        else:
            r = L[(L.population == pop) & (L.step == st)].iloc[0]; v, lo, hi = r.acc, r.acc_lo, r.acc_hi
        yy = y[i] + h - j * h
        a.barh(yy, v, height=h * 0.85, color=COL[j], label=lab if i == 0 else None)
        a.plot([lo, hi], [yy, yy], color="#333333", lw=0.6)
a.axvline(0, color="#888888", lw=0.5)
a.set_yticks(y, [s for _, s in POPS]); a.tick_params(length=0, pad=2)
a.set_xlabel("Accuracy gain added (points)", labelpad=1)
a.set_title("A. What each information set adds (same LightGBM)", loc="left", fontsize=7, fontweight="bold", x=0, pad=14)
a.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=1, columnspacing=1, borderaxespad=0)
a.grid(axis="x", color="#E3E3E3", lw=0.4); a.set_axisbelow(True); a.spines[:].set_visible(False)
rows = POPS + [("pooled", "Pooled")]
yb = np.arange(len(rows))[::-1]
for j, (meas, lab, mk) in enumerate([("gain over training majority", "shared baseline", "o"), ("disjoint pretest baselines, forward", "disjoint baselines", "s"), ("gain over mechanics G(M)", "beyond mechanics", "D")]):
    for i, (pop, _) in enumerate(rows):
        r = P[(P.population == pop) & (P.measure == meas)].iloc[0]
        yy = yb[i] + 0.22 - 0.22 * j
        b.plot([r.lo, r.hi], [yy, yy], color=COL[j], lw=0.9)
        b.plot(r.value, yy, mk, color=COL[j], ms=3.6, mec="white", mew=0.4, label=lab if i == 0 else None)
D = pd.read_csv(ROOT / "experiments" / "persistence_diff.csv").set_index(["model", "measure"]).loc[("separate models", "disjoint")]
yy = yb[-1] - 0.44
b.plot([D.lo, D.hi], [yy, yy], color="#CC79A7", lw=0.9); b.plot(D.value, yy, "^", color="#CC79A7", ms=3.8, mec="white", mew=0.4, label="+ sep. models")
b.axvline(0, color="#888888", lw=0.5)
b.set_yticks(yb, [s for _, s in rows]); b.tick_params(length=0, pad=2)
b.set_xlabel("Rank corr. of per-fund gains, 1st vs. 2nd test half", labelpad=1)
b.set_title("B. Persistence of manager predictability", loc="left", fontsize=7, fontweight="bold", x=0, pad=14)
b.legend(ncol=4, frameon=False, fontsize=5.3, loc="lower left", bbox_to_anchor=(-0.36, 1.02), handlelength=0.6, columnspacing=0.45, handletextpad=0.3, borderaxespad=0)
b.grid(axis="x", color="#E3E3E3", lw=0.4); b.set_axisbelow(True); b.spines[:].set_visible(False)
out = ROOT / "paper" / "figures" / "fig_central.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=250); print("wrote", out)
