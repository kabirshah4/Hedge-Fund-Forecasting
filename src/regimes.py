"""E5 market regimes (pre-specified in STATUS.md 2026-12-11). Long-history
rolling predictions; gain = model accuracy minus habit accuracy in fixed stress
quarters vs calm quarters; fund-bootstrap CI on the difference.
Writes experiments/regimes.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
STRESS = {"2008-09-30", "2008-12-31", "2009-03-31", "2011-09-30", "2015-09-30", "2018-12-31",
          "2020-03-31", "2020-06-30", "2022-03-31", "2022-06-30", "2022-09-30"}
rng = np.random.default_rng(5); rows = []
for name, d in [("hand-picked", "processed_long"), ("Form ADV", "processed_adv_long"), ("long-only", "processed_longonly_long")]:
    P = pd.read_parquet(ROOT / "data" / d / "rolling_preds.parquet", columns=["fund", "period", "y", "pred", "pred_majority"])
    P["g"] = (P["pred"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    P["stress"] = P["period"].dt.strftime("%Y-%m-%d").isin(STRESS)
    F = P.groupby(["fund", "stress"])["g"].mean().unstack().dropna() * 100
    diff = F[True] - F[False]
    bs = [diff.iloc[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    rows.append({"sample": name, "funds": len(F), "stress_q": P.loc[P.stress, "period"].nunique(),
                 "gain_stress": F[True].mean(), "gain_calm": F[False].mean(), "diff": diff.mean(),
                 "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
O = pd.DataFrame(rows); O.to_csv(ROOT / "experiments" / "regimes.csv", index=False)
print(O.round(2).to_string(index=False))
