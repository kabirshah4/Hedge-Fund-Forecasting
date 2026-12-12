"""E3 which funds are predictable (pre-specified in STATUS.md 2026-12-11).
Fund traits from the training period only (<= 2020-12-31); OLS of per-fund
test gain (LightGBM minus habit, points) on standardized traits; fund
bootstrap CIs. Writes experiments/who_gains2.csv."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
TRAITS = ["majority_share", "log_value", "age_years", "turnover", "top10", "log_n_holdings"]
rng = np.random.default_rng(3); rows = []
import os
SAMPLES = [("mutual funds 2006+", "processed_nqv2_long")] if os.environ.get("MF") == "1" else [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]
for name, d in SAMPLES:
    H = pd.read_parquet(ROOT / "data" / d / "holdings.parquet", columns=["fund", "period", "value_usd"])
    first = H.groupby("fund")["period"].min()
    H = H[H["period"] <= "2020-12-31"]
    L = pd.read_parquet(ROOT / "data" / d / "labels.parquet", columns=["fund", "period", "label", "kind"])
    L = L[(L["kind"] != "new") & (L["period"] <= "2020-12-31")]
    q = H.groupby(["fund", "period"])["value_usd"]
    top10 = q.apply(lambda v: v.nlargest(10).sum() / v.sum()).groupby("fund").mean()
    T = pd.DataFrame({
        "majority_share": L.groupby("fund")["label"].agg(lambda s: s.value_counts(normalize=True).iloc[0]),
        "log_value": np.log(q.sum().groupby("fund").median()),
        "age_years": (pd.Timestamp("2020-12-31") - first).dt.days / 365.25,
        "turnover": L.groupby("fund")["label"].agg(lambda s: (s != "HOLD").mean()),
        "top10": top10,
        "log_n_holdings": np.log(q.size().groupby("fund").median())})
    P = pd.read_parquet(ROOT / "data" / d / "rq1_test_preds.parquet")
    P["g"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
    F = T.join(P.groupby("fund")["g"].mean().mul(100), how="inner").dropna()
    Z = (F[TRAITS] - F[TRAITS].mean()) / F[TRAITS].std()
    X = np.column_stack([np.ones(len(F)), Z.to_numpy()]); y = F["g"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    B = []
    for _ in range(2000):
        i = rng.integers(0, len(F), len(F)); B.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    B = np.array(B)
    for k, t in enumerate(TRAITS, 1):
        rows.append({"sample": name, "funds": len(F), "trait": t, "coef_per_sd": b[k],
                     "ci_low": np.percentile(B[:, k], 2.5), "ci_high": np.percentile(B[:, k], 97.5)})
O = pd.DataFrame(rows); O.to_csv(ROOT / "experiments" / ("who_gains2_mf.csv" if os.environ.get("MF") == "1" else "who_gains2.csv"), index=False)
print(O.round(2).to_string(index=False))
