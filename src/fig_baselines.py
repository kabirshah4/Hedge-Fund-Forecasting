"""Figure 1: gain in mean per-fund accuracy over each fund's majority action for
behavioral and mechanical baselines and LightGBM, Form ADV and hand-picked hedge funds,
95% fund-bootstrap CIs. From experiments*/framework_baselines.csv and mechanical.csv.
Writes paper/figures/fig_baselines.pdf."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rows = [("global majority", "Pooled majority"), ("Markov (fund x last action)", "Markov: habit"),
        ("logistic (fund + last action)", "Logistic: habit"), ("MECH", "Logistic: habit+mech."), ("GM", "LightGBM: habit+mech."),
        ("L3 + stock characteristics (main)", "LightGBM: all features")]
series = [("experiments_adv", "Form ADV", "#0072B2"), ("experiments", "Hand-picked", "#E69F00")]
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.35, 1.7))
fig.subplots_adjust(left=0.36, right=0.97, bottom=0.2, top=0.86)
h = 0.36
Lad = pd.read_csv(ROOT / "experiments" / "ladder.csv")
name_cp = {"experiments_adv": "Form ADV hedge funds", "experiments": "hand-picked hedge funds"}
for j, (d, name, c) in enumerate(series):
    F = pd.read_csv(ROOT / d / "framework_baselines.csv").set_index("model")
    C = pd.read_csv(ROOT / "experiments" / "cross_population.csv").set_index("population").loc[name_cp[d]]
    cp = {"logistic (fund + last action)": "habit", "MECH": "lm", "GM": "gm", "L3 + stock characteristics (main)": "lightgbm"}
    for i, (k, lab) in enumerate(rows):
        # rows 3-6 from the matched-row decomposition (cross_population.py) so Figure 1 equals Table crosspop
        g, lo, hi = (C[cp[k] + "_gain"], C[cp[k] + "_lo"], C[cp[k] + "_hi"]) if k in cp else (F.loc[k, "gain"], F.loc[k, "gain_lo"], F.loc[k, "gain_hi"])
        if k in ("GM", "L3 + stock characteristics (main)"):  # LightGBM bars from the identical-learner ladder (single source)
            Ld = Lad[(Lad.population == name_cp[d]) & (Lad.window == "main")].set_index("step")
            g = Ld.loc["level M" if k == "GM" else "level X", "acc"]; lo, hi = (Ld.loc["X - maj", "acc_lo"], Ld.loc["X - maj", "acc_hi"]) if k != "GM" else (C["gm_lo"], C["gm_hi"])
        y = len(rows) - 1 - i + (h / 2 if j == 0 else -h / 2)
        ax.barh(y, g, height=h * 0.92, color=c, label=name if i == 0 else None)
        ax.plot([lo, hi], [y, y], color="#333333", linewidth=0.6)
        if j == 0:
            ax.text(max(hi, g) + 0.15, y, f"{g:+.1f}", va="center", fontsize=6, color="#333333")
ax.set_yticks(range(len(rows)), [lab for _, lab in rows][::-1])
ax.axvline(0, color="#999999", linewidth=0.6)
ax.set_xlabel("Gain over fund majority (accuracy points)", fontsize=6.5, labelpad=1)
ax.tick_params(length=0, pad=2)
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#DDDDDD", linewidth=0.4); ax.set_axisbelow(True)
fig.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.6, 1.0), handlelength=1.2, borderaxespad=0)
out = ROOT / "paper" / "figures" / "fig_baselines.pdf"
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=300); print("wrote", out)
