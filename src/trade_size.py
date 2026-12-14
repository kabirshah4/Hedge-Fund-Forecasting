"""E4 trade size (pre-specified in STATUS.md 2026-12-11). Target: log change in
shares on existing positions, clipped to [-3, 3]. LightGBM regressor, same
features and time split as baselines.py. Baseline: each fund's training median.
Metric: out-of-sample R^2 relative to the baseline, per-fund gain with fund
bootstrap CI; secondary: rows where the label is not HOLD.
Writes experiments/trade_size.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import FEATURES
ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(11); rows = []


def r2(y, f, base):
    return 1 - ((y - f) ** 2).sum() / ((y - base) ** 2).sum()


import os
SAMPLES = [("mutual funds 2006+", "processed_nqv2_long")] if os.environ.get("MF") == "1" else [("hand-picked", "processed"), ("Form ADV", "processed_adv"), ("long-only", "processed_longonly")]
for name, d in SAMPLES:
    F = pd.read_parquet(ROOT / "data" / d / "features.parquet")
    L = pd.read_parquet(ROOT / "data" / d / "labels.parquet", columns=["fund", "cusip", "period", "shares", "shares_prev_adj"])
    D = F.merge(L, on=["fund", "cusip", "period"], how="inner")
    D = D[D["shares_prev_adj"] > 0]
    CLIP = float(os.environ.get("CLIP", "3"))
    D["t"] = np.log((D["shares"] + 1) / (D["shares_prev_adj"] + 1)).clip(-CLIP, CLIP)
    tr, va, te = D[D.period <= "2020-12-31"], D[(D.period > "2020-12-31") & (D.period <= "2021-12-31")], D[D.period > "2021-12-31"].copy()
    params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
    m = lgb.train(params, lgb.Dataset(tr[FEATURES], tr["t"], categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[FEATURES], va["t"], categorical_feature=["fund_id"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    te["f"] = m.predict(te[FEATURES], num_iteration=m.best_iteration)
    te["b"] = te["fund"].map(tr.groupby("fund")["t"].median()).fillna(tr["t"].median())
    for sub, T in [("all", te), ("non-hold", te[te["label"] != "HOLD"])]:
        pf = T.groupby("fund").apply(lambda g: r2(g["t"], g["f"], g["b"]) if len(g) > 20 else np.nan).dropna()
        bs = [pf.iloc[rng.integers(0, len(pf), len(pf))].median() for _ in range(2000)]
        rows.append({"sample": name, "rows": sub, "n": len(T), "r2_pooled": r2(T["t"], T["f"], T["b"]),
                     "spearman": T[["t", "f"]].corr("spearman").iloc[0, 1], "median_fund_r2": pf.median(),
                     "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5), "funds": len(pf)})
O = pd.DataFrame(rows); O.to_csv(ROOT / "experiments" / ("trade_size_mf.csv" if os.environ.get("MF") == "1" else ("trade_size.csv" if os.environ.get("CLIP", "3") == "3" else f"trade_size_clip{os.environ['CLIP']}.csv")), index=False)
print(O.round(3).to_string(index=False))
