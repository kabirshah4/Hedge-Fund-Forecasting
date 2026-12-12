"""Step 34: one figure for "why not 71%?" (third review: the gap is unexplained).

Collects, from results already computed, the best accuracy our pipeline
reaches when each difference from Cohen, Lu and Nguyen's setting is moved
toward theirs, one at a time: their protocol, their model class, fund-level
mutual-fund data, more training history, an earlier period, and an oracle
that knows each fund's direction in quarter t. Each row: the per-fund
majority baseline and the model's mean per-fund accuracy. Their reported
52% -> 71% is the reference.

Outputs: experiments/gap71.csv, paper/figures/fig_gap71.pdf
Usage:  .venv/bin/python src/gap71.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "experiments"


def extra(folder, model):
    d = pd.read_csv(ROOT / folder / "rq1_extra.csv").set_index("model")
    return d.loc["majority (per fund, training years)", "mean_fund_accuracy"] * 100, d.loc[model, "mean_fund_accuracy"] * 100


def main():
    rows = []
    b, m = extra("experiments", "LightGBM")
    rows.append(("Hedge funds, 13F (main)", b, m))
    seq = pd.read_csv(E / "rq1_sequence_models.csv")
    seq = seq[seq["check"] == "main split"].set_index("model")["mean_fund_accuracy"] * 100
    rows.append(("+ their model class (LSTM)", seq["majority (per fund)"], seq["LSTM (pooled, 8-quarter sequences)"]))
    rob = pd.read_csv(E / "rq1_robustness.csv")
    mf = rob[rob["check"] == "Mimicking Finance protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
    rows.append(("+ their protocol (per-fund, rolling 20/8)", mf["majority (per fund)"], max(mf["LightGBM per fund"], mf["LightGBM pooled"])))
    lc = pd.read_csv(E / "learning_curves.csv")
    lc = lc[lc["sample"] == "hedge funds, hand-picked"].sort_values("train_quarters")
    rows.append((f"  with only {int(lc['train_quarters'].iloc[1])} training quarters", b, b + lc["gain"].iloc[1]))
    pc = pd.read_csv(E / "positive_controls.csv")
    ep = pc[pc["check"] == "earlier period"].iloc[0]
    rows.append(("+ earlier period (test 2017-19)", ep["base"], ep["model"]))
    lh = ROOT / "experiments_long" / "rolling_fund_year.csv"
    if lh.exists():  # history from 2004, retrained yearly; mean per fund, as elsewhere
        Y = pd.read_csv(lh)
        for lab, sel in [("+ history from 2004 (test 2022-26)", Y["year"] >= 2022), ("+ pre-2013 years (test 2008-12)", Y["year"] <= 2012)]:
            y = Y[sel]
            for c in ["acc", "acc_majority"]:
                y = y.assign(**{c + "_n": y[c] * y["rows"]})
            g = y.groupby("fund")[["acc_n", "acc_majority_n", "rows"]].sum()
            rows.append((lab, (g["acc_majority_n"] / g["rows"]).mean() * 100, (g["acc_n"] / g["rows"]).mean() * 100))
    b2, m2 = extra("experiments_longonly", "LightGBM")
    rows.append(("Long-only managers, 13F", b2, m2))
    if (ROOT / "experiments_nport" / "rq1_extra.csv").exists():
        b3, m3 = extra("experiments_nport", "LightGBM")
        rows.append(("Mutual funds, fund level (N-PORT)", b3, m3))
        _, m4 = extra("experiments_nport", "LightGBM + oracle fund buy share at t")
        rows.append(("+ oracle: fund's direction at t", b3, m4))
    rep = ROOT / "experiments_nqv2_long"
    if (rep / "rq1_sequence_models.csv").exists():  # public replication, 2006-2026 (N-Q/N-CSR + N-PORT)
        S = pd.read_csv(rep / "rq1_sequence_models.csv")
        S = S[S["check"] == "their protocol"].groupby("model")["mean_fund_accuracy"].mean() * 100
        rows.append(("Replication: mutual funds 2006-26, LSTM", S["majority (per fund)"], S["LSTM per fund"]))
        Rb = pd.read_csv(rep / "rq1_robustness.csv")
        Rb = Rb[Rb["check"] == "Mimicking Finance protocol"].pivot_table(index="variant", columns="model", values="mean_fund_accuracy") * 100
        nq = Rb[Rb.index < "2019"]
        rows.append(("  N-Q years 2011-18, pooled LightGBM", nq["majority (per fund)"].mean(), nq["LightGBM pooled"].mean()))
    rows.append(("Cohen, Lu & Nguyen (reported)", 52.0, 71.0))
    R = pd.DataFrame(rows, columns=["setting", "baseline", "model"])
    R["gain"] = R["model"] - R["baseline"]
    R.to_csv(E / "gap71.csv", index=False)
    print(R.round(1).to_string(index=False))

    plt.rcParams.update({"font.family": "serif", "font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.33, 2.15))
    y = range(len(R))[::-1]
    for yi, (_, r) in zip(y, R.iterrows()):
        ref = r["setting"].startswith("Cohen")
        col = "#b2182b" if ref else "#2166ac"
        ax.plot([r["baseline"], r["model"]], [yi, yi], color=col, lw=1.2, zorder=1)
        ax.scatter([r["baseline"]], [yi], s=14, facecolors="white", edgecolors=col, zorder=2, linewidths=0.9)
        ax.scatter([r["model"]], [yi], s=14, color=col, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(R["setting"])
    ax.axvline(71, color="#b2182b", lw=0.6, ls=":")
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(45, 75)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(ROOT / "paper" / "figures" / "fig_gap71.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(E / "fig_gap71.png", dpi=200)


if __name__ == "__main__":
    main()
