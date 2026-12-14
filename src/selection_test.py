"""Habit vs selection, direct test (reviewer request W1). Within each fund-quarter that has both
buys and sells, how well does a model rank bought above sold positions?
- combined: main LightGBM (all features)
- position-only: LightGBM without fund-level features (fund id, fund activity, fund history, n_holdings, EPU)
- fund-only: constant within a fund-quarter, so within AUC = 0.5 by construction (not fitted)
Null: buy/sell labels permuted within each fund-quarter (keeps each fund's direction, destroys
stock-specific information), 1000 permutations. Output: <EXP>/selection_test.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import baselines as B

FUNDLVL = ["fund_id", "fund_changed", "fund_buy_share", "fund_hist_mean_action", "n_holdings", "epu_lag1"]
POS = [f for f in B.FEATURES if f not in FUNDLVL]
T = pd.read_parquet(B.PROC / "features.parquet")
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END].copy()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
def fit(F):
    cat = ["fund_id"] if "fund_id" in F else []
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=cat)], callbacks=[lgb.early_stopping(100, verbose=False)])
    pr = m.predict(te[F], num_iteration=m.best_iteration); return pr[:, 2] - pr[:, 0]
te["s_comb"], te["s_pos"] = fit(B.FEATURES), fit(POS)
D = te[te.y != 1].copy(); D["b"] = (D.y == 2).astype(int)
D = D.groupby(["fund", "q"]).filter(lambda g: g.b.nunique() == 2 and len(g) >= 4)
groups = [(g.b.to_numpy(), g.s_comb.to_numpy(), g.s_pos.to_numpy(), f) for (f, q), g in D.groupby(["fund", "q"])]
def mean_auc(idx_s, labels):
    a = pd.Series([roc_auc_score(l, g[idx_s]) for l, g in zip(labels, groups)]).groupby([g[3] for g in groups]).mean()
    return a.mean()
real = {k: mean_auc(i, [g[0] for g in groups]) for k, i in [("combined", 1), ("position-only", 2)]}
rng = np.random.default_rng(0); null = []
for _ in range(1000):
    null.append(mean_auc(1, [rng.permutation(g[0]) for g in groups]))
null = np.array(null)
rows = [{"model": k, "within_auc": v, "null_mean": null.mean(), "null_p95": np.percentile(null, 95), "null_p99": np.percentile(null, 99.9),
         "p_perm": float((null >= v).mean()), "fund_quarters": len(groups), "funds": D.fund.nunique()} for k, v in real.items()]
rows.append({"model": "fund-only (constant within fund-quarter)", "within_auc": 0.5})
R = pd.DataFrame(rows); R.to_csv(B.EXP / "selection_test.csv", index=False); print(R.round(4).to_string(index=False))
