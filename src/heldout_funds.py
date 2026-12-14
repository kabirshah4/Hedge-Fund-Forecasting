"""Held-out managers (pre-registered 2026-12-14). 5 folds by fund: train LightGBM on 80% of funds
(<= 2020, early stopping on their 2021), test 2022+ on the held-out 20%, with fund identity removed
(fund_id unusable for unseen funds). Baseline for unseen funds: global training majority and, as a
reference only, the held-out fund's own training majority (not available in practice for a new manager).
Compare with the known-fund model without fund_id on the same funds. Output: <EXP>/heldout_funds.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd

import baselines as B

F = [c for c in B.FEATURES if c != "fund_id"]
T = pd.read_parquet(B.PROC / "features.parquet")
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
funds = np.array(sorted(T.fund.unique())); rng = np.random.default_rng(0); rng.shuffle(funds)
folds = np.array_split(funds, 5)
tr_all = T[T.period <= B.TRAIN_END]
fmaj = tr_all.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())


def fit(tr, va):
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y), 2000, valid_sets=[lgb.Dataset(va[F], va.y)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


# known-fund model without fund_id (all funds in training)
va_all = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
te_all = T[T.period > B.VAL_END]
mk = fit(tr_all, va_all)
known = pd.Series(mk.predict(te_all[F], num_iteration=mk.best_iteration).argmax(1) == te_all.y.to_numpy(), index=te_all.index)

parts = []
for k, hold in enumerate(folds):
    inn = ~T.fund.isin(hold)
    tr = T[inn & (T.period <= B.TRAIN_END)]; va = T[inn & (T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
    te = T[~inn & (T.period > B.VAL_END)]
    m = fit(tr, va)
    glob = int(tr.y.value_counts().idxmax())
    parts.append(pd.DataFrame({"fund": te.fund.to_numpy(), "y": te.y.to_numpy(),
                               "hit_unseen": m.predict(te[F], num_iteration=m.best_iteration).argmax(1) == te.y.to_numpy(),
                               "hit_global": te.y.to_numpy() == glob,
                               "hit_ownmaj": te.fund.map(fmaj).fillna(glob).to_numpy() == te.y.to_numpy(),
                               "hit_known": known.loc[te.index].to_numpy()}))
    print("fold", k, flush=True)
D = pd.concat(parts)
pf = D.groupby("fund")[["hit_unseen", "hit_global", "hit_ownmaj", "hit_known"]].mean() * 100
rb = np.random.default_rng(0); idx = [rb.integers(0, len(pf), len(pf)) for _ in range(2000)]


def ci(v):
    v = v.to_numpy(); return np.percentile([v[i].mean() for i in idx], [2.5, 97.5])


rows = []
for name, a, b in [("unseen-fund model vs global majority", "hit_unseen", "hit_global"),
                   ("unseen-fund model vs own-fund majority (reference)", "hit_unseen", "hit_ownmaj"),
                   ("known-fund model (no fund id) vs own-fund majority", "hit_known", "hit_ownmaj"),
                   ("unseen minus known", "hit_unseen", "hit_known")]:
    d = pf[a] - pf[b]
    rows.append({"comparison": name, "mean": d.mean(), "lo": ci(d)[0], "hi": ci(d)[1], "funds": len(pf)})
for c in pf.columns:
    rows.append({"comparison": f"accuracy {c}", "mean": pf[c].mean(), "lo": ci(pf[c])[0], "hi": ci(pf[c])[1], "funds": len(pf)})
R = pd.DataFrame(rows); R.to_csv(B.EXP / "heldout_funds.csv", index=False); print(R.round(2).to_string(index=False))
