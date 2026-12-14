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

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.2, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.33, 2.15))
    # Preserve the original PDF crop in points, independent of label widths.
    from matplotlib.transforms import Bbox
    pdf_box = Bbox.from_bounds(0, 0, 232.585625 / 72, 154.623125 / 72)
    fig.subplots_adjust(left=0.56, right=0.945, bottom=0.18, top=0.90)
    short_labels = {
        "Hedge funds, 13F (main)": "Hedge funds (13F, main)",
        "+ their model class (LSTM)": "LSTM model",
        "+ their protocol (per-fund, rolling 20/8)": "Per-fund protocol (rolling 20/8)",
        "+ earlier period (test 2017-19)": "Earlier test (2017–19)",
        "+ history from 2004 (test 2022-26)": "History from 2004 (test 2022–26)",
        "+ pre-2013 years (test 2008-12)": "Pre-2013 (test 2008–12)",
        "Long-only managers, 13F": "Long-only managers (13F)",
        "Mutual funds, fund level (N-PORT)": "Fund-level mutual funds (N-PORT)",
        "+ oracle: fund's direction at t": "Oracle (fund direction at t)",
        "Replication: mutual funds 2006-26, LSTM": "Mutual funds (2006–26, LSTM)",
        "  N-Q years 2011-18, pooled LightGBM": "N-Q (2011–18, pooled LightGBM)",
    }
    y = range(len(R))[::-1]
    blue, orange = "#0072B2", "#B54C00"
    for yi, row in zip(y, R.itertuples()):
        color = orange if row.setting.startswith("Cohen") else blue
        ax.plot([row.baseline, row.model], [yi, yi], color=color, lw=1, zorder=2)
        ax.plot(row.baseline, yi, "o", ms=4.2, mfc="white", mec=color, mew=0.85,
                label="Baseline" if yi == y[0] else None)
        ax.plot(row.model, yi, "D", ms=3.1, color=color,
                label="Model" if yi == y[0] else None)
    labels = [short_labels.get(label, label.strip().removeprefix("with only "))
              for label in R["setting"]]
    ax.set_yticks(list(y), labels)
    ax.set_ylim(-0.55, len(R) - 0.45)
    ax.axvline(71, color=orange, lw=0.7, ls=":", zorder=1)
    ax.set_xlabel("Accuracy (%)", labelpad=1)
    ax.set_xlim(45, 75)
    ax.set_xticks([45, 55, 65, 71, 75])
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.4)
    ax.set_axisbelow(True)
    fig.legend(loc="upper right", bbox_to_anchor=(0.96, 1), ncol=2, frameon=False,
               handlelength=1, handletextpad=0.4, columnspacing=1, borderaxespad=0)
    fig.savefig(ROOT / "paper" / "figures" / "fig_gap71.pdf", bbox_inches=pdf_box)
    fig.savefig(E / "fig_gap71.png", dpi=200)


if __name__ == "__main__":
    main()
