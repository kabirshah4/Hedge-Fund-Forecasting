"""Pre-specified (STATUS.md 2026-12-17, NX): nested G(M+X) vs G(M); helpers from ladder.py (R): identical-learner ladder, ranking-reversal robustness and
persistence attenuation across five populations.
Writes experiments/ladder.csv, ladder_ranks.csv, ladder_rankprob.csv, ladder_persistence.csv."""
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import baselines as B  # only for the FEATURES list

ROOT = Path(__file__).resolve().parent.parent
POPS = [("Form ADV hedge funds", "adv"), ("hand-picked hedge funds", "main"), ("long-only managers", "longonly"),
        ("N-PORT funds", "nport"), ("N-PORT fund families", "nportparent")]
MAIN = {"nport": ("2021-06-30", "2021-12-31"), "nportparent": ("2021-06-30", "2021-12-31")}
SAME = ("2019-12-31", "2021-06-30", "2021-12-31")  # identical window: train 2020Q1-2021Q2, val 2021H2
HALF = pd.Timestamp("2024-03-31")
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
LADDER = {"ID": ["fund_id"], "H": ["fund_id", "last", "act_lag2", "act_lag3"],
          "M": ["fund_id", "last", "act_lag2", "act_lag3", "fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]}
rng = np.random.default_rng(0)


def prep(smp):
    suf = "" if smp == "main" else f"_{smp}"
    T = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "features.parquet")
    T["ret_lag1"] = T.ret_lag1.fillna(0)
    g = T.groupby(["fund", "q"])
    T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
    T["drift"] = T.ret_lag1 - T.book_ret
    T["wdev"] = T.log_weight - g.log_weight.transform("mean")
    T["rel_rank"] = T.rank_in_fund / T.n_holdings
    T["last"] = T.act_lag1.fillna(-1)
    T["fund_id"] = pd.factorize(T.fund)[0]
    return T, suf


def fit(tr, va, te, F):
    cat = ["fund_id"] if "fund_id" in F else []
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=cat)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(te[F], num_iteration=m.best_iteration)


def run(T, suf, start, tr_end, va_end, published):
    tr = T[(T.period > start) & (T.period <= tr_end)]; va = T[(T.period > tr_end) & (T.period <= va_end)]; te = T[T.period > va_end].copy()
    probs = {k: fit(tr, va, te, F) for k, F in LADDER.items()}
    if published:
        Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
        te = te.merge(Pp[["fund", "cusip", "period", "pred_majority", "p_sell", "p_hold", "p_buy"]], on=["fund", "cusip", "period"], how="left", validate="1:1")
        keep = te.p_buy.notna().to_numpy(); te = te[keep].reset_index(drop=True)
        probs = {k: v[keep] for k, v in probs.items()}; probs["X"] = te[["p_sell", "p_hold", "p_buy"]].to_numpy()
    else:
        probs["X"] = fit(tr, va, te, [f for f in B.FEATURES if f in T.columns] + (["fund_id"] if "fund_id" not in B.FEATURES else []))
        maj = tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
        te["pred_majority"] = te.fund.map(maj).fillna(1)
        te = te.reset_index(drop=True)
    freq = tr.groupby("fund").y.value_counts(normalize=True).unstack().reindex(columns=[0, 1, 2]).fillna(0)
    fr = freq.reindex(te.fund).fillna(1 / 3).to_numpy().clip(1e-3, 1); fr /= fr.sum(1, keepdims=True)
    y = te.y.to_numpy().astype(int); ix = np.arange(len(te))
    te["c_maj"] = (te.pred_majority.to_numpy() == y).astype(float); te["ll_base"] = -np.log(fr[ix, y])
    for k, p in probs.items():
        te[f"c_{k}"] = (p.argmax(1) == y).astype(float); te[f"ll_{k}"] = -np.log(p[ix, y].clip(1e-6, 1)); te[f"s_{k}"] = p[:, 2] - p[:, 0]
    return te


def wauc(D, k):
    E = D[D.y != 1].assign(b=lambda x: (x.y == 2).astype(int))
    r = [(f, roc_auc_score(x.b, x[f"s_{k}"])) for (f, q), x in E.groupby(["fund", "q"]) if x.b.nunique() == 2 and len(x) >= 4]
    return pd.DataFrame(r, columns=["f", "a"]).groupby("f").a.mean()


def fb(v, n=5000):
    v = np.asarray(v); return np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], [2.5, 97.5])


def cells(D, cols):
    S = D.groupby(["fund", "q"])[cols].agg("sum"); C = D.groupby(["fund", "q"]).size()
    fu, qu = D.fund.unique(), np.sort(D.q.unique()); fi = {f: i for i, f in enumerate(fu)}; qi = {q: i for i, q in enumerate(qu)}
    a, b = S.index.get_level_values(0).map(fi), S.index.get_level_values(1).map(qi)
    M = {c: np.zeros((len(fu), len(qu))) for c in cols}; N = np.zeros((len(fu), len(qu)))
    for c in cols: M[c][a, b] = S[c].to_numpy()
    N[a, b] = C.to_numpy()
    return M, N


def draw(M, N, r):
    nf, nq = N.shape
    wf = np.bincount(r.integers(0, nf, nf), minlength=nf); wq = np.bincount(r.integers(0, nq, nq), minlength=nq)
    den = N @ wq; ok = (den > 0) & (wf > 0)
    return {c: 100 * np.sum(wf[ok] * (M[c] @ wq)[ok] / den[ok]) / wf[ok].sum() for c in M}



LADDER["MX"] = LADDER["M"] + [f for f in B.FEATURES if f not in LADDER["M"]]
rows = []
for name, smp in POPS:
    T, suf = prep(smp)
    tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    te = te.merge(Pp[["fund", "cusip", "period", "pred_majority"]], on=["fund", "cusip", "period"], validate="1:1").reset_index(drop=True)
    y = te.y.to_numpy().astype(int); ix = np.arange(len(te)); te["c_maj"] = (te.pred_majority == te.y).astype(float)
    for k in ["M", "MX"]:
        p = fit(tr, va, te, LADDER[k]); te[f"c_{k}"] = (p.argmax(1) == y).astype(float); te[f"ll_{k}"] = -np.log(p[ix, y].clip(1e-6, 1)); te[f"s_{k}"] = p[:, 2] - p[:, 0]
    g = te.groupby("fund"); A = {k: g[f"c_{k}"].mean() * 100 for k in ["maj", "M", "MX"]}
    v = A["MX"] - A["M"]; lo, hi = fb(v)
    Mx, Nx = cells(te, ["c_M", "c_MX"]); r1 = np.random.default_rng(1)
    t = np.array([(lambda d: d["c_MX"] - d["c_M"])(draw(Mx, Nx, r1)) for _ in range(2000)]); tlo, thi = np.percentile(t, [2.5, 97.5])
    w = (wauc(te, "MX") - wauc(te, "M")).dropna(); wlo, whi = fb(w)
    l = g.ll_M.mean() - g.ll_MX.mean(); llo, lhi = fb(l)
    rows.append({"population": name, "gm": (A["M"] - A["maj"]).mean(), "gmx": (A["MX"] - A["maj"]).mean(), "gmx_lo": fb(A["MX"] - A["maj"])[0], "gmx_hi": fb(A["MX"] - A["maj"])[1],
                 "extra": v.mean(), "lo": lo, "hi": hi, "tw_lo": tlo, "tw_hi": thi, "auc": w.mean(), "auc_lo": wlo, "auc_hi": whi, "ll": l.mean(), "ll_lo": llo, "ll_hi": lhi})
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "ladder_nested.csv", index=False); print(R.round(2).to_string(index=False))
