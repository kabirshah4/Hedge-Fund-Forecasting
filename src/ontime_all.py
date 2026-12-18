"""Pre-specified (STATUS.md 2026-12-18, E2d): Form ADV gain when every input (universe, size ranks, 13F implied
prices, ticker map, holdings) comes only from 13F reports filed by the 45-day deadline (SAMPLE=advotpit), vs the
primary point-in-time sample. Per-fund gain over fund majority, fund-bootstrap CI (2000 draws, seed 7)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(7); rows = []
for lab, d in [("primary (on-time holdings)", "processed_adv"), ("all inputs on-time", "processed_advotpit")]:
    D = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    acc = lambda c: (D[c] == D.y).groupby(D.fund).mean() * 100
    g = (acc("pred_lightgbm") - acc("pred_majority")).dropna()
    bs = [g.iloc[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    rows.append({"sample": lab, "rows": len(D), "funds": len(g), "gain": g.mean(),
                 "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "ontime_all.csv", index=False); print(R.round(2).to_string(index=False))
