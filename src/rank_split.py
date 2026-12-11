"""2,000-stock run split by size: LightGBM gain over the majority baseline on
stocks ranked 1-500 vs 501-2000 (rank by institutional value at the quarter
of the prediction). Mean per-fund accuracy; 95% CI by resampling funds.
Writes experiments/rank_split.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
rows = []
for name, d in [("hand-picked", "u2000"), ("Form ADV", "adv_u2000"), ("long-only", "longonly_u2000")]:
    P = pd.read_parquet(ROOT / "data" / f"processed_{d}" / "rq1_test_preds.parquet")
    U = pd.read_parquet(ROOT / "data" / f"processed_{d}" / "universe.parquet")[["period", "cusip", "rank"]]
    P = P.merge(U, on=["period", "cusip"], how="left")
    P["bucket"] = np.where(P["rank"] <= 500, "1-500", np.where(P["rank"] <= 2000, "501-2000", "unranked"))
    P["d"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    for b in ["1-500", "501-2000"]:
        g = P[P["bucket"] == b].groupby("fund")["d"].mean() * 100
        boot = [g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)).mean() for _ in range(2000)]
        rows.append({"sample": name, "ranks": b, "rows": int((P["bucket"] == b).sum()), "funds": len(g),
                     "gain_points": g.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
    print(name, "unranked rows:", int((P["bucket"] == "unranked").sum()))
R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments" / "rank_split.csv", index=False)
print(R.round(2).to_string(index=False))
