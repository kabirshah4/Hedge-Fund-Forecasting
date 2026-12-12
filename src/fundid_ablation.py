"""Fund-identity ablation (reviewer request). Same LightGBM settings as baselines.py.
Variants: full; without fund_id; without fund_id and fund_hist_mean_action; identity only
(fund_id, fund_hist_mean_action, act_lag1). Output: <EXP>/fundid_ablation.csv"""
import lightgbm as lgb
import pandas as pd
import baselines as B

T = pd.read_parquet(B.PROC / "features.parquet")
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END]
maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())
base = (te["fund"].map(maj).fillna(int(tr.y.value_counts().idxmax())) == te.y).groupby(te.fund).mean().mean()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
V = {"full": B.FEATURES,
     "no fund_id": [f for f in B.FEATURES if f != "fund_id"],
     "no fund identity": [f for f in B.FEATURES if f not in ("fund_id", "fund_hist_mean_action")],
     "identity only": ["fund_id", "fund_hist_mean_action", "act_lag1"]}
rows = []
for k, F in V.items():
    cat = ["fund_id"] if "fund_id" in F else []
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(te[F], num_iteration=m.best_iteration).argmax(1)
    acc = pd.Series(p == te.y.to_numpy()).groupby(te.fund.to_numpy()).mean().mean()
    rows.append({"variant": k, "fund_acc": 100 * acc, "gain": 100 * (acc - base)})
R = pd.DataFrame(rows); R.to_csv(B.EXP / "fundid_ablation.csv", index=False); print(R.round(2).to_string(index=False))
