"""Pre-specified (STATUS.md R9, E2a): membership overlap of the on-time-only universe with the current one, and the
Form ADV gain restricted to test positions whose quarter t-1 stock is in both universes (fund-bootstrap CI)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
A = pd.read_parquet(ROOT / "data" / "processed" / "universe.parquet", columns=["period", "cusip"])
B = pd.read_parquet(ROOT / "data" / "processed_ontime" / "universe.parquet", columns=["period", "cusip"])
common = sorted(set(A.period) & set(B.period))
ov = pd.Series({p: len(set(A[A.period == p].cusip) & set(B[B.period == p].cusip)) / len(set(A[A.period == p].cusip)) for p in common})
P = pd.read_parquet(ROOT / "data" / "processed_adv" / "rq1_test_preds.parquet")
P["prev"] = P.period - pd.offsets.QuarterEnd(1)
both = set(map(tuple, B[["period", "cusip"]].values))
P["in_both"] = [(p, c) in both for p, c in zip(P.prev, P.cusip)]
rng = np.random.default_rng(7); rows = []
for lab, D in [("all", P), ("on-time universe only", P[P.in_both])]:
    acc = lambda c: (D[c] == D.y).groupby(D.fund).mean() * 100
    g = (acc("pred_lightgbm") - acc("pred_majority")).dropna()
    bs = [g.iloc[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    rows.append({"sample": lab, "rows": len(D), "gain": g.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
R = pd.DataFrame(rows); R["overlap_mean"] = ov.mean(); R["overlap_min"] = ov.min(); R["quarters"] = len(common); R["rows_kept"] = P.in_both.mean()
R.to_csv(ROOT / "experiments" / "ontime_universe.csv", index=False); print(R.round(3).to_string(index=False))
