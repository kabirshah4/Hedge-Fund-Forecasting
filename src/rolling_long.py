"""Long-history, expanding-window evaluation (2004-2026 samples).

For each test year y from FIRST_TEST on: train LightGBM on all fund-quarters
with period <= end of y-2, early-stop on year y-1, predict year y. Every
prediction is made with data that would have been available at the time, and
each year is out of sample once. The majority baseline per fund comes from the
same training rows.

Outputs (SAMPLE=long | adv_long | longonly_long):
  <PROC>/rolling_preds.parquet   fund, cusip, q, period, y, label, pred,
                                 p_sell, p_hold, p_buy, pred_majority, year
  <EXP>/rolling_by_year.csv      year, funds, rows, accuracy gain (points),
                                 majority accuracy, model accuracy
  <EXP>/rolling_fund_year.csv    fund, year, rows, acc, acc_majority, logloss,
                                 logloss_majority  (inputs to fund_skill.py)

Usage: SAMPLE=long .venv/bin/python src/rolling_long.py [first_test_year]
"""

import sys

import numpy as np
import pandas as pd

import baselines as BS
import robustness as RB
import sample as SMP

# Form ADV and long-only cohorts are selected in 2012-2013: their pre-2013
# years are training data only (docs/decisions.md, 2026-12-10).
_DEFAULT = 2013 if SMP.FUND_SAMPLE in ("adv", "longonly") else 2008
FIRST_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT
EPS = 1e-6


def main() -> None:
    T = pd.read_parquet(SMP.PROC / "features.parquet")
    T["year"] = T["period"].dt.year
    years = sorted(y for y in T["year"].unique() if y >= FIRST_TEST)
    preds = []
    for y in years:
        tr, va, te = T[T["year"] <= y - 2], T[T["year"] == y - 1], T[T["year"] == y]
        if tr.empty or va.empty or te.empty:
            continue
        m, it = RB.fit(tr, va, BS.FEATURES, RB.PARAMS)
        pr = m.predict(te[BS.FEATURES], num_iteration=it)
        out = te[["fund", "cusip", "q", "period", "y", "year"] + (["label"] if "label" in te else [])].copy()
        out["pred"] = pr.argmax(1)
        out[["p_sell", "p_hold", "p_buy"]] = pr
        out["pred_majority"] = RB.majority_pred(tr, te)
        # majority "probabilities": the fund's training class frequencies
        # Laplace-smoothed (one pseudo-count per class) so an unseen class is not infinitely costly
        cnt = tr.groupby("fund")["y"].value_counts().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0) + 1
        freq = cnt.div(cnt.sum(1), axis=0)
        f = freq.reindex(te["fund"]).fillna(tr["y"].value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)).to_numpy()
        out["ll"] = -np.log(np.clip(pr[np.arange(len(te)), te["y"].to_numpy()], EPS, 1))
        out["ll_majority"] = -np.log(np.clip(f[np.arange(len(te)), te["y"].to_numpy()], EPS, 1))
        preds.append(out)
        g = out.assign(c=out["pred"] == out["y"], b=out["pred_majority"] == out["y"]).groupby("fund")[["c", "b"]].mean()
        print(f"{y}: train {len(tr):,} test {len(te):,} funds {len(g)} gain {(g['c'] - g['b']).mean() * 100:+.2f} rounds {it}", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(SMP.PROC / "rolling_preds.parquet", index=False)
    P["c"], P["b"] = P["pred"] == P["y"], P["pred_majority"] == P["y"]
    FY = P.groupby(["fund", "year"]).agg(rows=("y", "size"), acc=("c", "mean"), acc_majority=("b", "mean"),
                                         logloss=("ll", "mean"), logloss_majority=("ll_majority", "mean")).reset_index()
    FY.to_csv(SMP.EXP / "rolling_fund_year.csv", index=False)
    BY = FY.groupby("year").apply(lambda d: pd.Series({
        "funds": len(d), "rows": d["rows"].sum(), "acc_model": d["acc"].mean() * 100,
        "acc_majority": d["acc_majority"].mean() * 100,
        "gain_points": (d["acc"] - d["acc_majority"]).mean() * 100})).reset_index()
    BY.to_csv(SMP.EXP / "rolling_by_year.csv", index=False)
    print(BY.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
