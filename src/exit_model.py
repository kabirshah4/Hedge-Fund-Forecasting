"""Pre-specified (STATUS.md 2026-12-17, E): dedicated exit-vs-retain model vs simple rules,
within fund-quarter AUC. Output <EXP>/exit_model.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import baselines as B
import sample as SMP

T = pd.read_parquet(B.PROC / "features.parquet")
L = pd.read_parquet(B.PROC / "labels.parquet")[["fund", "cusip", "period", "shares"]]
T = T.merge(L, on=["fund", "cusip", "period"], how="left", validate="1:1")
T["e"] = (T.shares == 0).astype(int)
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END].copy()
P = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
m = lgb.train(P, lgb.Dataset(tr[B.FEATURES], tr.e, categorical_feature=["fund_id"]), 2000,
              valid_sets=[lgb.Dataset(va[B.FEATURES], va.e, categorical_feature=["fund_id"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
te["lgb"] = m.predict(te[B.FEATURES], num_iteration=m.best_iteration)
te["small"], te["young"], te["lastsell"] = -te.log_weight, -te.holding_age, (te.act_lag1 == 0).astype(float)
S = ["lgb", "small", "young", "lastsell"]
r = []
for (f, q), g in te.groupby(["fund", "q"]):
    if g.e.nunique() == 2:
        r.append([f] + [roc_auc_score(g.e, g[s].fillna(g[s].median())) for s in S])
A = pd.DataFrame(r, columns=["fund"] + S).groupby("fund").mean()
best = A[S[1:]].mean().idxmax(); A["lgb_minus_best_rule"] = A.lgb - A[best]
rng = np.random.default_rng(0)
rows = []
for c in S + ["lgb_minus_best_rule"]:
    v = A[c].to_numpy(); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    rows.append({"measure": c, "auc": v.mean(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                 "funds": len(v), "fund_quarters": len(r), "best_rule": best, "exit_share": te.e.mean()})
R = pd.DataFrame(rows); R.to_csv(SMP.EXP / "exit_model.csv", index=False); print(R.round(3).to_string(index=False))
