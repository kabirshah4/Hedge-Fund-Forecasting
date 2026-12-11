"""Which funds get the LightGBM gain? Per-fund test gain (LightGBM minus the
fund's majority action, points) against fund traits measured on the TRAINING
period only (<= TRAIN_END): habit (share of training labels equal to the
previous action), activity (share of non-HOLD labels), majority share, size
(median holdings) and training rows. Spearman rank correlations with
fund-resampled 95% CIs, and the gain by habit tercile.
Writes experiments/who_gains.csv and experiments/who_gains_terciles.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
TRAIN_END = pd.Timestamp("2020-12-31")
SAMPLES = [("hand-picked", "", ""), ("Form ADV", "_adv", "_adv"), ("long-only", "_longonly", "_longonly")]
HOLD = 1

rows, terc = [], []
for name, dsuf, esuf in SAMPLES:
    F = pd.read_parquet(ROOT / "data" / f"processed{dsuf}" / "features.parquet")
    P = pd.read_csv(ROOT / f"experiments{esuf}" / "rq1_per_fund.csv")
    P["gain"] = (P["lightgbm"] - P["majority"]) * 100
    tr = F[F["period"] <= TRAIN_END]
    g = tr.groupby("fund")
    traits = pd.DataFrame({
        "habit": g.apply(lambda d: (d["y"] == d["act_lag1"]).mean()),
        "activity": g["y"].apply(lambda s: (s != HOLD).mean()),
        "majority_share": g["y"].apply(lambda s: s.value_counts(normalize=True).iloc[0]),
        "median_holdings": g["n_holdings"].median(),
        "train_rows": g.size(),
    })
    D = P.set_index("fund").join(traits, how="inner").dropna()
    for t in traits.columns:
        rho = spearmanr(D[t], D["gain"]).statistic
        bs = []
        for _ in range(2000):
            s = D.iloc[rng.integers(0, len(D), len(D))]
            bs.append(spearmanr(s[t], s["gain"]).statistic)
        rows.append({"sample": name, "trait": t, "funds": len(D), "spearman": rho,
                     "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5)})
    D["habit_tercile"] = pd.qcut(D["habit"], 3, labels=["low", "mid", "high"])
    for k, s in D.groupby("habit_tercile", observed=True):
        terc.append({"sample": name, "habit_tercile": k, "funds": len(s), "mean_gain": s["gain"].mean(),
                     "median_gain": s["gain"].median(), "habit_mean": s["habit"].mean()})
    print(name, "funds", len(D), "| positive-gain funds:", int((D["gain"] > 0).sum()), flush=True)

R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "who_gains.csv", index=False)
T = pd.DataFrame(terc); T.to_csv(ROOT / "experiments" / "who_gains_terciles.csv", index=False)
print(R.round(2).to_string(index=False)); print(T.round(2).to_string(index=False))

# Why the median fund gains 0: for many funds the model reproduces the
# majority action; where it departs (>5% of rows differ) it gains more.
dep = []
for name, dsuf, _ in SAMPLES:
    P = pd.read_parquet(ROOT / "data" / f"processed{dsuf}" / "rq1_test_preds.parquet")
    g = P.assign(same=P["pred_lightgbm"] == P["pred_majority"],
                 d=(P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"])).groupby("fund").agg(
        same=("same", "mean"), d=("d", "mean"))
    away = g[g["same"] < 0.95]["d"] * 100
    bs = [away.iloc[rng.integers(0, len(away), len(away))].mean() for _ in range(2000)]
    dep.append({"sample": name, "funds": len(g), "funds_majority_95": int((g["same"] >= 0.95).sum()),
                "funds_depart": len(away), "gain_depart": away.mean(),
                "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
DP = pd.DataFrame(dep); DP.to_csv(ROOT / "experiments" / "who_gains_departs.csv", index=False)
print(DP.round(2).to_string(index=False))
