"""Crowding with the Lakonishok-Shleifer-Vishny (1992) herding measure (design in
STATUS.md before running). Writes experiments/lsv_crowding.csv."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0); rows = []
def af(n, p):
    k = np.arange(n + 1); return float((binom.pmf(k, n, p) * np.abs(k / n - p)).sum())
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    P["buy"] = (P["y"] == 2).astype(int); P["trd"] = (P["y"] != 1).astype(int)
    g = P.groupby(["cusip", "q"])
    P["nb"] = g["buy"].transform("sum") - P["buy"]; P["nt"] = g["trd"].transform("sum") - P["trd"]
    Q = P[P["trd"] == 1].groupby("q").agg(b=("buy", "sum"), t=("trd", "sum")); pbar = (Q["b"] / Q["t"]).to_dict()
    P = P[P["nt"] >= 3].copy()
    P["pb"] = P["q"].map(pbar); P["p"] = P["nb"] / P["nt"]
    cache = {}
    def adj(n, p):
        key = (int(n), round(p, 4))
        if key not in cache: cache[key] = af(int(n), p)
        return cache[key]
    P["lsv"] = (P["p"] - P["pb"]).abs() - [adj(n, p) for n, p in zip(P["nt"], P["pb"])]
    P["t"] = pd.qcut(P["lsv"].rank(method="first"), 3, labels=[0, 1, 2]).astype(int)
    P["gain"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    F = P[P["t"].isin([0, 2])].groupby(["fund", "t"])["gain"].mean().unstack().dropna()
    F["d"] = F[2] - F[0]
    bs = [F["d"].iloc[rng.integers(0, len(F), len(F))].mean() for _ in range(2000)]
    rows.append({"sample": name, "funds": len(F), "mean_lsv": P["lsv"].mean(), "diff": 100 * F["d"].mean(),
                 "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "lsv_crowding.csv", index=False)
print(R.round(3).to_string(index=False))
