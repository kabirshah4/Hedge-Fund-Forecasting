"""Pre-specified (STATUS.md 2026-12-17, C): cross-population decomposition on matched rows, heterogeneity
robustness and ranking changes. Writes experiments/cross_population.csv, cross_population_hetero.csv,
cross_population_ranks.csv."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.sparse import hstack, csr_matrix
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
POPS = [("Form ADV hedge funds", "adv"), ("hand-picked hedge funds", "main"), ("long-only managers", "longonly"),
        ("N-PORT funds", "nport"), ("N-PORT fund families", "nportparent")]
SPLITS = {"nport": ("2021-06-30", "2021-12-31"), "nportparent": ("2021-06-30", "2021-12-31")}
SPLIT_HALF = pd.Timestamp("2024-03-31")
NUM = ["act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
rng = np.random.default_rng(0)
out, het, ranks = [], [], []


def fb(v, n=5000):
    v = np.asarray(v); return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [2.5, 97.5])


def twoway(D, a, b, n=5000):
    c = (D[a] == D.y).astype(float) - (D[b] == D.y).astype(float)
    S = pd.DataFrame({"f": D.fund, "q": D.q, "c": c}).groupby(["f", "q"]).c.agg(["sum", "count"]).reset_index()
    fu, qu = S.f.unique(), S.q.unique(); fi = {f: i for i, f in enumerate(fu)}; qi = {q: i for i, q in enumerate(qu)}
    Ms, Mc = np.zeros((len(fu), len(qu))), np.zeros((len(fu), len(qu)))
    Ms[S.f.map(fi), S.q.map(qi)] = S["sum"]; Mc[S.f.map(fi), S.q.map(qi)] = S["count"]
    r = np.random.default_rng(1); bs = []
    for _ in range(n):
        wf = np.bincount(r.integers(0, len(fu), len(fu)), minlength=len(fu)); wq = np.bincount(r.integers(0, len(qu), len(qu)), minlength=len(qu))
        num, den = Ms @ wq, Mc @ wq; ok = (den > 0) & (wf > 0)
        bs.append(100 * np.sum(wf[ok] * num[ok] / den[ok]) / wf[ok].sum())
    return np.percentile(bs, [2.5, 97.5])


for name, smp in POPS:
    suf = "" if smp == "main" else f"_{smp}"
    tr_end, va_end = map(pd.Timestamp, SPLITS.get(smp, ("2020-12-31", "2021-12-31")))
    T = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "features.parquet")
    T["ret_lag1"] = T.ret_lag1.fillna(0)
    g = T.groupby(["fund", "q"])
    T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
    T["drift"] = T.ret_lag1 - T.book_ret
    T["wdev"] = T.log_weight - g.log_weight.transform("mean")
    T["rel_rank"] = T.rank_in_fund / T.n_holdings
    T["last"] = T.act_lag1.fillna(-1)
    T["fund_id"] = pd.factorize(T.fund)[0]
    tr, va, te = T[T.period <= tr_end].copy(), T[(T.period > tr_end) & (T.period <= va_end)].copy(), T[T.period > va_end].copy()
    # logistic habit and habit + mechanics
    for d in (tr, te):
        d[NUM] = d[NUM].astype(float).fillna(0); d["lastc"] = d["last"].astype(int).astype(str)
    for key, cols in [("habit", []), ("lm", NUM)]:
        enc = OneHotEncoder(handle_unknown="ignore").fit(tr[["fund", "lastc"]])
        parts = lambda d: [enc.transform(d[["fund", "lastc"]])]
        if cols:
            sc = StandardScaler().fit(tr[cols]); parts = lambda d, sc=sc, enc=enc: [enc.transform(d[["fund", "lastc"]]), csr_matrix(sc.transform(d[cols]))]
        m = LogisticRegression(max_iter=1000).fit(hstack(parts(tr)).tocsr(), tr.y)
        te["pred_" + key] = m.predict(hstack(parts(te)).tocsr())
    # LightGBM on mechanics inputs
    MECH = ["fund_id", "last", "act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
    mm = lgb.train(P, lgb.Dataset(tr[MECH], tr.y, categorical_feature=["fund_id"]), 2000,
                   valid_sets=[lgb.Dataset(va[MECH], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    te["pred_gm"] = mm.predict(te[MECH], num_iteration=mm.best_iteration).argmax(1)
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    D = te[["fund", "cusip", "period", "q", "y", "pred_habit", "pred_lm", "pred_gm"]].merge(
        Pp[["fund", "cusip", "period", "pred_lightgbm", "pred_majority", "p_sell", "p_hold", "p_buy"]], on=["fund", "cusip", "period"], validate="1:1")
    acc = lambda c, d=D: (d[c] == d.y).groupby(d.fund).mean() * 100
    A = pd.DataFrame({k: acc("pred_" + k) for k in ["majority", "habit", "lm", "gm", "lightgbm"]})
    row = {"population": name, "funds": len(A), "rows": len(D), "majority_acc": A.majority.mean(), "lightgbm_acc": A.lightgbm.mean()}
    for k in ["habit", "lm", "gm", "lightgbm"]:
        v = A[k] - A.majority; lo, hi = fb(v); row.update({f"{k}_gain": v.mean(), f"{k}_lo": lo, f"{k}_hi": hi})
    v = A.lightgbm - A.gm; lo, hi = fb(v); tlo, thi = twoway(D, "pred_lightgbm", "pred_gm")
    v90 = np.percentile([v.to_numpy()[rng.integers(0, len(v), len(v))].mean() for _ in range(10000)], [5, 95])
    row.update({"extra": v.mean(), "extra_lo": lo, "extra_hi": hi, "extra_tw_lo": tlo, "extra_tw_hi": thi, "extra_equiv_margin": max(abs(v90[0]), abs(v90[1]))})
    out.append(row); print(row, flush=True)
    # heterogeneity robustness
    F = T[T.period <= tr_end]
    freq = F.groupby("fund").y.value_counts(normalize=True).unstack().reindex(columns=[0, 1, 2]).fillna(0)
    ent = -(freq * np.log(freq.clip(lower=1e-9))).sum(1)
    pr = D[["p_sell", "p_hold", "p_buy"]].to_numpy().clip(1e-6, 1)
    fr = freq.reindex(D.fund).to_numpy().clip(1e-3, 1); fr = fr / fr.sum(1, keepdims=True)
    yy = D.y.to_numpy().astype(int)
    D["llgain"] = np.log(pr[np.arange(len(D)), yy]) - np.log(fr[np.arange(len(D)), yy])
    D["half"] = np.where(D.period <= SPLIT_HALF, "H1", "H2")
    H = {}
    for h, d in D.groupby("half"):
        H[h] = pd.DataFrame({"g_maj": acc("pred_lightgbm", d) - acc("pred_majority", d), "g_mech": acc("pred_lightgbm", d) - acc("pred_gm", d),
                             "ll": d.groupby("fund").llgain.mean(), "base": acc("pred_majority", d)})
    J = H["H1"].join(H["H2"], lsuffix="1", rsuffix="2", how="inner").join(ent.rename("ent"), how="inner").dropna()
    def pspear(d):
        Z = d[["g_maj1", "g_maj2", "base1", "ent"]].rank()
        C = np.column_stack([np.ones(len(Z)), Z.base1, Z.ent])
        r1 = Z.g_maj1 - C @ np.linalg.lstsq(C, Z.g_maj1, rcond=None)[0]; r2 = Z.g_maj2 - C @ np.linalg.lstsq(C, Z.g_maj2, rcond=None)[0]
        return np.corrcoef(r1, r2)[0, 1]
    for meas, f in [("persistence: gain over majority", lambda d: spearmanr(d.g_maj1, d.g_maj2).statistic),
                    ("persistence: gain over mechanics G(M)", lambda d: spearmanr(d.g_mech1, d.g_mech2).statistic),
                    ("persistence: log-loss gain over training frequencies", lambda d: spearmanr(d.ll1, d.ll2).statistic),
                    ("persistence: gain over majority, partial (baseline acc, entropy)", pspear)]:
        bs = [f(J.iloc[rng.integers(0, len(J), len(J))]) for _ in range(2000)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); het.append({"population": name, "measure": meas, "value": f(J), "lo": lo, "hi": hi, "funds": len(J)})
    print(pd.DataFrame(het[-4:]).round(2).to_string(index=False), flush=True)

R = pd.DataFrame(out); R.to_csv(ROOT / "experiments" / "cross_population.csv", index=False)
pd.DataFrame(het).to_csv(ROOT / "experiments" / "cross_population_hetero.csv", index=False)
K = R[["population", "lightgbm_acc", "lightgbm_gain", "extra"]].copy()
for c in ["lightgbm_acc", "lightgbm_gain", "extra"]:
    K["rank_" + c] = K[c].rank(ascending=False).astype(int)
K.to_csv(ROOT / "experiments" / "cross_population_ranks.csv", index=False)
print(R.round(2).to_string(index=False)); print(K.to_string(index=False))
