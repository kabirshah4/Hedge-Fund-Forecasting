"""Pre-specified (STATUS.md 2026-12-17, N): LightGBM on the mechanics model's inputs vs plus all other
features; separates model flexibility from extra information. Output <EXP>/mech_nonlinear.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import baselines as B
import sample as SMP

T = pd.read_parquet(B.PROC / "features.parquet")
T["ret_lag1"] = T.ret_lag1.fillna(0)
g = T.groupby(["fund", "q"])
T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
T["drift"] = T.ret_lag1 - T.book_ret
T["wdev"] = T.log_weight - g.log_weight.transform("mean")
T["rel_rank"] = T.rank_in_fund / T.n_holdings
T["last"] = T.act_lag1.fillna(-1)
MECH = ["fund_id", "last", "act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
FULL = MECH + [f for f in B.FEATURES if f not in MECH]
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END].copy()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
for name, F in [("gm", MECH), ("gmx", FULL)]:
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    pr = m.predict(te[F], num_iteration=m.best_iteration); te["pred_" + name] = pr.argmax(1); te["s_" + name] = pr[:, 2] - pr[:, 0]
Pp = pd.read_parquet(SMP.PROC / "rq1_test_preds.parquet")
D = te.merge(Pp[["fund", "cusip", "period", "pred_lightgbm", "pred_majority"]], on=["fund", "cusip", "period"], how="inner", validate="1:1")
acc = lambda c: (D[c] == D.y).groupby(D.fund).mean() * 100
A = pd.DataFrame({"maj": acc("pred_majority"), "gm": acc("pred_gm"), "gmx": acc("pred_gmx"), "gx": acc("pred_lightgbm")})
Lm = pd.read_csv(SMP.EXP / "mechanical.csv").set_index("measure").loc["mech_gain_over_majority"]
def wauc(col):
    E = D[D.y != 1].assign(b=lambda x: (x.y == 2).astype(int))
    r = [(f, roc_auc_score(x.b, x[col])) for (f, q), x in E.groupby(["fund", "q"]) if x.b.nunique() == 2 and len(x) >= 4]
    return pd.DataFrame(r, columns=["f", "a"]).groupby("f").a.mean()
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v); return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], [2.5, 97.5])
rows = [{"measure": "L(M) gain [mechanical.csv]", "value": Lm.value, "lo": Lm.lo, "hi": Lm.hi}]
for name, v in [("G(M) gain", A.gm - A.maj), ("G(M+X) gain", A.gmx - A.maj), ("published G(X) gain", A.gx - A.maj),
                ("G(M+X) - G(M): extra information", A.gmx - A.gm), ("published G(X) - G(M)", A.gx - A.gm),
                ("within AUC G(M)", wauc("s_gm")), ("within AUC G(M+X)", wauc("s_gmx"))]:
    lo, hi = ci(v.dropna()); rows.append({"measure": name, "value": float(v.mean()), "lo": lo, "hi": hi})
# two-way (fund x quarter) bootstrap of G(M+X) - G(M): resample funds and quarters independently (pre-spec T)
D["c"] = (D.pred_gmx == D.y).astype(float) - (D.pred_gm == D.y).astype(float)
S = D.groupby(["fund", "q"]).c.agg(["sum", "count"]).reset_index()
fu, qu = S.fund.unique(), S.q.unique(); fi = {f: i for i, f in enumerate(fu)}; qi = {q: i for i, q in enumerate(qu)}
Ms, Mc = np.zeros((len(fu), len(qu))), np.zeros((len(fu), len(qu)))
Ms[S.fund.map(fi), S.q.map(qi)] = S["sum"]; Mc[S.fund.map(fi), S.q.map(qi)] = S["count"]
r2 = np.random.default_rng(1); bs = []
for _ in range(5000):
    wf = np.bincount(r2.integers(0, len(fu), len(fu)), minlength=len(fu)); wq = np.bincount(r2.integers(0, len(qu), len(qu)), minlength=len(qu))
    num, den = Ms @ wq, Mc @ wq; ok = (den > 0) & (wf > 0)
    bs.append(100 * np.sum(wf[ok] * num[ok] / den[ok]) / wf[ok].sum())
lo, hi = np.percentile(bs, [2.5, 97.5]); rows.append({"measure": "extra information, fund x quarter CI", "value": float((A.gmx - A.gm).mean()), "lo": lo, "hi": hi})
D[["fund", "cusip", "period", "q", "y", "pred_gm", "pred_gmx", "pred_lightgbm", "pred_majority"]].to_parquet(SMP.EXP / "mech_nonlinear_preds.parquet", index=False)
R = pd.DataFrame(rows); R["funds"] = len(A); R.to_csv(SMP.EXP / "mech_nonlinear.csv", index=False); print(R.round(3).to_string(index=False))
