"""Pre-specified (STATUS.md 2026-12-17, M): LightGBM vs a logistic habit model that also sees
mechanical portfolio forces (drift/rebalancing, fund-wide scaling, size). Output <EXP>/mechanical.csv"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import hstack, csr_matrix
import baselines as B
import sample as SMP

T = pd.read_parquet(B.PROC / "features.parquet")
T["ret_lag1"] = T.ret_lag1.fillna(0)
g = T.groupby(["fund", "q"])
T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
T["drift"] = T.ret_lag1 - T.book_ret
T["wdev"] = T.log_weight - g.log_weight.transform("mean")
T["rel_rank"] = T.rank_in_fund / T.n_holdings
NUM = ["act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
tr, te = T[T.period <= B.TRAIN_END].copy(), T[T.period > B.VAL_END].copy()
for d in (tr, te):
    d[NUM] = d[NUM].astype(float).fillna(0); d["last"] = d.act_lag1.fillna(-1).astype(int).astype(str)
enc, sc = OneHotEncoder(handle_unknown="ignore"), StandardScaler()
X = lambda d, fit=False: hstack([(enc.fit_transform if fit else enc.transform)(d[["fund", "last"]]),
                                 csr_matrix((sc.fit_transform if fit else sc.transform)(d[NUM]))]).tocsr()
Xtr = X(tr, True); m = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, tr.y)
pm = m.predict_proba(X(te)); te["pred_mech"] = pm.argmax(1); te["s_mech"] = pm[:, 2] - pm[:, 0]
P = pd.read_parquet(SMP.PROC / "rq1_test_preds.parquet")
D = te.merge(P[["fund", "cusip", "period", "pred_lightgbm", "pred_majority", "p_buy", "p_sell"]],
             on=["fund", "cusip", "period"], how="inner", validate="1:1")
D["s_lgb"] = D.p_buy - D.p_sell
acc = lambda c: (D[c] == D.y).groupby(D.fund).mean()
A = pd.DataFrame({"maj": acc("pred_majority"), "mech": acc("pred_mech"), "lgb": acc("pred_lightgbm")})
def wauc(col):
    E = D[D.y != 1].assign(b=lambda x: (x.y == 2).astype(int))
    r = [(f, roc_auc_score(x.b, x[col])) for (f, q), x in E.groupby(["fund", "q"]) if x.b.nunique() == 2 and len(x) >= 4]
    return pd.DataFrame(r, columns=["f", "a"]).groupby("f").a.mean()
W = pd.DataFrame({"mech": wauc("s_mech"), "lgb": wauc("s_lgb")}).dropna()
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v); return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)], [2.5, 97.5])
rows = []
for name, v in [("mech_gain_over_majority", 100 * (A.mech - A.maj)), ("lgb_gain_over_majority", 100 * (A.lgb - A.maj)),
                ("lgb_minus_mech", 100 * (A.lgb - A.mech)), ("within_auc_mech", W.mech), ("within_auc_lgb", W.lgb),
                ("within_auc_lgb_minus_mech", W.lgb - W.mech)]:
    lo, hi = ci(v); rows.append({"measure": name, "value": float(np.mean(v)), "lo": lo, "hi": hi, "funds": len(v)})
R = pd.DataFrame(rows); R.to_csv(SMP.EXP / "mechanical.csv", index=False); print(R.round(3).to_string(index=False))
print(pd.Series(m.coef_[:, -len(NUM):].tolist(), index=["sell", "hold", "buy"]).to_string(), NUM)
