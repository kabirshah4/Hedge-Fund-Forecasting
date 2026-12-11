"""H3 crowding (pre-registered in STATUS.md): is LightGBM's gain over the
majority rule larger where other sample funds herd on the same stock-quarter?
herding = |buy share - 0.5| among OTHER funds that bought or sold the stock that
quarter (leave-one-fund-out, >=2 others). Terciles; per-fund gain; top minus
bottom, fund-bootstrap CI. Writes experiments/crowding.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0); rows = []
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    P["buy"] = (P["y"] == 2).astype(int); P["trd"] = (P["y"] != 1).astype(int)
    g = P.groupby(["cusip", "q"])
    P["nb"] = g["buy"].transform("sum") - P["buy"]; P["nt"] = g["trd"].transform("sum") - P["trd"]
    P = P[P["nt"] >= 2].copy()
    P["herd"] = (P["nb"] / P["nt"] - 0.5).abs()
    P["t"] = pd.qcut(P["herd"].rank(method="first"), 3, labels=[0, 1, 2]).astype(int)
    P["gain"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    F = P[P["t"].isin([0, 2])].groupby(["fund", "t"])["gain"].mean().unstack().dropna()
    F["d"] = F[2] - F[0]
    bs = [F["d"].iloc[rng.integers(0, len(F), len(F))].mean() for _ in range(2000)]
    rows.append({"sample": name, "funds": len(F), "rows": len(P), "gain_low": 100 * F[0].mean(), "gain_high": 100 * F[2].mean(),
                 "diff": 100 * F["d"].mean(), "lo": 100 * np.percentile(bs, 2.5), "hi": 100 * np.percentile(bs, 97.5)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "crowding.csv", index=False)
print(R.round(2).to_string(index=False))
