"""Aggregation test (design written in STATUS.md before running): are
multi-book firms (multi-strategy or quant) less predictable, holding fixed
position count and the fund's majority-baseline accuracy? Per-fund OLS,
fund-bootstrap CI on the multi-book coefficient. Writes experiments/aggregation.csv."""
import numpy as np, pandas as pd
from robustness import style_groups, PROC, ROOT
P = pd.read_parquet(PROC / "rq1_test_preds.parquet")
P["sty"] = P["fund"].map(style_groups())
P["c"] = (P["pred_lightgbm"] == P["y"]).astype(float) - (P["pred_majority"] == P["y"]).astype(float)
P["m"] = (P["pred_majority"] == P["y"]).astype(float)
F = P.groupby("fund").agg(gain=("c", "mean"), base=("m", "mean"), sty=("sty", "first"),
                          n=("cusip", "size"), nq=("q", "nunique")).reset_index()
F = F[F["sty"].notna() & ~F["sty"].str.startswith("Berkshire")]
F["multi"] = F["sty"].isin(["Multi-strategy", "Quantitative"]).astype(float)
F["logpos"] = np.log(F["n"] / F["nq"])
X = np.column_stack([np.ones(len(F)), F["multi"], F["logpos"], F["base"]]); y = 100 * F["gain"].values
b = np.linalg.lstsq(X, y, rcond=None)[0]
rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    i = rng.integers(0, len(F), len(F))
    if X[i, 1].std() == 0: continue
    bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][1])
r = {"funds": len(F), "multi_funds": int(F["multi"].sum()), "coef_multi": b[1], "lo": np.percentile(bs, 2.5),
     "hi": np.percentile(bs, 97.5), "coef_logpos": b[2], "coef_base": b[3],
     "raw_gain_multi": y[F["multi"] == 1].mean(), "raw_gain_other": y[F["multi"] == 0].mean()}
pd.DataFrame([r]).to_csv(ROOT / "experiments" / "aggregation.csv", index=False)
print({k: round(v, 2) for k, v in r.items()})
