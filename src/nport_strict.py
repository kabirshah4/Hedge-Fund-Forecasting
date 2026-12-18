"""Pre-specified (STATUS.md R9, E2b): N-PORT gain with every fund-quarter whose input report (quarter t-1) or label
report (t) was amended or first filed more than 60 days after quarter end removed. Cluster CIs by registrant."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
A = pd.read_csv(ROOT / "experiments" / "nport_amend.csv", parse_dates=["period"])
bad = set(map(tuple, A[A.amended | (A.lag_first > 60)][["SERIES_ID", "period"]].values))
P = pd.read_parquet(ROOT / "data" / "processed_nport" / "rq1_test_preds.parquet")
P["sid"] = P.fund.str.split().str[0]; P["prev"] = P.period - pd.offsets.QuarterEnd(1)
drop = [((s, p) in bad) or ((s, q) in bad) for s, p, q in zip(P.sid, P.period, P.prev)]
P["drop"] = drop
H = pd.read_parquet(ROOT / "data" / "processed_nport" / "holdings.parquet", columns=["fund", "cik"]).drop_duplicates("fund").set_index("fund").cik
rng = np.random.default_rng(7); rows = []
for lab, D in [("all", P), ("strict", P[~P["drop"]])]:
    acc = lambda c: (D[c] == D.y).groupby(D.fund).mean() * 100
    g = (acc("pred_lightgbm") - acc("pred_majority")).dropna(); cl = g.index.map(H)
    s = g.groupby(cl).agg(["sum", "count"]); bs = []
    for _ in range(2000):
        i = rng.integers(0, len(s), len(s)); bs.append(s["sum"].values[i].sum() / s["count"].values[i].sum())
    rows.append({"sample": lab, "rows": len(D), "funds": len(g), "gain": g.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
R = pd.DataFrame(rows); R["dropped_share"] = P["drop"].mean(); R.to_csv(ROOT / "experiments" / "nport_strict.csv", index=False); print(R.round(3))
