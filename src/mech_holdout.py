"""Pre-specified (STATUS.md 2026-12-17, N), retrospective extension on 2026Q3 (not part of the original
frozen test): fund majority, L(M), G(M), G(X) on the holdout quarter. Usage: python mech_holdout.py adv|main
Output: experiments/mech_holdout_<base>.csv"""
import os, sys
from pathlib import Path
base = sys.argv[1] if len(sys.argv) > 1 else "adv"
os.environ["SAMPLE"] = f"{base}ho"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import baselines as B
ROOT = Path(__file__).resolve().parent.parent
T = pd.read_parquet(ROOT / "data" / f"processed_{base}ho" / "features.parquet")
T["ret_lag1"] = T.ret_lag1.fillna(0); g = T.groupby(["fund", "q"])
T["drift"] = T.ret_lag1 - (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
T["wdev"] = T.log_weight - g.log_weight.transform("mean"); T["rel_rank"] = T.rank_in_fund / T.n_holdings
T["last"] = T.act_lag1.fillna(-1)
NUM = ["act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
MECH = ["fund_id", "last"] + NUM
tr = T[T.period <= B.TRAIN_END].copy(); va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
ho = T[T.period == pd.Timestamp("2026-09-30")].copy()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
pred = {}
for name, F in [("G(M)", MECH), ("G(X)", B.FEATURES)]:
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    pred[name] = m.predict(ho[F], num_iteration=m.best_iteration).argmax(1)
for d in (tr, ho):
    d[NUM] = d[NUM].astype(float).fillna(0); d["lastс"] = d["last"].astype(int).astype(str)
enc, sc = OneHotEncoder(handle_unknown="ignore"), StandardScaler()
X = lambda d, fit=False: hstack([(enc.fit_transform if fit else enc.transform)(d[["fund", "lastс"]]),
                                 csr_matrix((sc.fit_transform if fit else sc.transform)(d[NUM]))]).tocsr()
pred["L(M)"] = LogisticRegression(max_iter=1000, C=1.0).fit(X(tr, True), tr.y).predict(X(ho))
maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax()); glob = int(tr.y.value_counts().idxmax())
y = ho.y.to_numpy(); f = ho.fund.to_numpy(); hb = ho.fund.map(maj).fillna(glob).to_numpy() == y
A = pd.DataFrame({"f": f, "maj": hb, **{k: v == y for k, v in pred.items()}}).groupby("f").mean() * 100
rng = np.random.default_rng(0); draws = [rng.integers(0, len(A), len(A)) for _ in range(5000)]
rows = []
for name, v in [("L(M) gain", A["L(M)"] - A.maj), ("G(M) gain", A["G(M)"] - A.maj), ("G(X) gain", A["G(X)"] - A.maj),
                ("G(X) - G(M)", A["G(X)"] - A["G(M)"])]:
    v = v.to_numpy(); bs = [v[d].mean() for d in draws]
    rows.append({"measure": name, "value": v.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "funds": len(A)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / f"mech_holdout_{base}.csv", index=False); print(R.round(3).to_string(index=False))
