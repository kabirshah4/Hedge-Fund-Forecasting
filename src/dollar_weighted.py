"""Dollar-weighted accuracy (design in STATUS.md before running): weight each test
position by its value at t-1. Writes experiments/dollar_weighted.csv."""
from pathlib import Path
import numpy as np, pandas as pd
import build_labels as BL
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0); rows = []
for name, d in [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]:
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    H = pd.read_parquet(ROOT / "data" / d / "holdings.parquet", columns=["fund", "period", "cusip", "value_usd"])
    H["q"] = BL.quarter_number(H["period"]) + 1
    H = H.groupby(["fund", "cusip", "q"], as_index=False)["value_usd"].sum()
    P = P.merge(H, on=["fund", "cusip", "q"], how="left")
    P["w"] = P["value_usd"].fillna(0).clip(lower=0)
    P = P[P["w"] > 0]
    P["g"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    F = P.groupby("fund").apply(lambda x: np.average(x["g"], weights=x["w"])) * 100
    bs = [F.iloc[rng.integers(0, len(F), len(F))].mean() for _ in range(2000)]
    rows.append({"sample": name, "funds": len(F), "dollar_gain": F.mean(), "median": F.median(),
                 "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "matched_share": len(P)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "dollar_weighted.csv", index=False)
print(R.round(2).to_string(index=False))
