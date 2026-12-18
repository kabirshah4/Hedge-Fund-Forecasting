"""Pre-specified (STATUS.md 2026-12-17, R): identical-learner ladder, ranking-reversal robustness and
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


lad, rk, prs, store = [], [], [], {}
for name, smp in POPS:
    T, suf = prep(smp)
    tr_end, va_end = MAIN.get(smp, ("2020-12-31", "2021-12-31"))
    for win, args in [("main", ("1900-01-01", tr_end, va_end, True)), ("identical", (*SAME, False))]:
        D = run(T, suf, *map(pd.Timestamp, args[:3]), args[3])
        store[(name, win)] = D
        acc = lambda c, d=D: d.groupby("fund")[c].mean() * 100
        ll = lambda c, d=D: d.groupby("fund")[c].mean()
        A = {k: acc(f"c_{k}") for k in ["maj", "ID", "H", "M", "X"]}
        L = {k: ll(f"ll_{k}") for k in ["base", "ID", "H", "M", "X"]}
        W = {k: wauc(D, k) for k in ["ID", "H", "M", "X"]}
        Mx, Nx = cells(D, ["c_maj", "c_ID", "c_H", "c_M", "c_X"])
        r1 = np.random.default_rng(1); tw = [draw(Mx, Nx, r1) for _ in range(2000)]
        for a, b in [("ID", "maj"), ("H", "ID"), ("M", "H"), ("X", "M"), ("X", "maj")]:
            v = A[a] - A[b]; lo, hi = fb(v)
            t = np.array([d[f"c_{a}"] - d[f"c_{b}"] for d in tw]); tlo, thi = np.percentile(t, [2.5, 97.5])
            vl = L[b if b != "maj" else "base"] - L[a]; llo, lhi = fb(vl)
            row = {"population": name, "window": win, "step": f"{a} - {b}", "acc": v.mean(), "acc_lo": lo, "acc_hi": hi,
                   "acc_tw_lo": tlo, "acc_tw_hi": thi, "ll_gain": vl.mean(), "ll_lo": llo, "ll_hi": lhi}
            if b != "maj":
                w = (W[a] - W[b]).dropna(); wlo, whi = fb(w); row.update({"auc_diff": w.mean(), "auc_lo": wlo, "auc_hi": whi})
            lad.append(row)
        for k in ["ID", "H", "M", "X"]:
            lad.append({"population": name, "window": win, "step": f"level {k}", "acc": (A[k] - A["maj"]).mean(),
                        "ll_gain": (L["base"] - L[k]).mean(), "auc_diff": W[k].mean()})
        rk.append({"population": name, "window": win, "raw_acc": A["X"].mean(), "gain_maj": (A["X"] - A["maj"]).mean(),
                   "gain_mech": (A["X"] - A["M"]).mean(), "ll_gain": (L["base"] - L["X"]).mean(),
                   "gain_maj_H1": (acc("c_X", D[D.period <= HALF]) - acc("c_maj", D[D.period <= HALF])).mean(),
                   "gain_maj_H2": (acc("c_X", D[D.period > HALF]) - acc("c_maj", D[D.period > HALF])).mean(),
                   "raw_H1": acc("c_X", D[D.period <= HALF]).mean(), "raw_H2": acc("c_X", D[D.period > HALF]).mean()})
        store[(name, win, "cells")] = (Mx, Nx)
        print(name, win, "done", flush=True)
    # persistence attenuation (main window)
    D = store[(name, "main")]
    H = {}
    for h, d in [("1", D[D.period <= HALF]), ("2", D[D.period > HALF])]:
        g = d.groupby("fund"); H[h] = pd.DataFrame({"gm": (g.c_X.mean() - g.c_maj.mean()) * 100, "gx": (g.c_X.mean() - g.c_M.mean()) * 100})
    J = H["1"].join(H["2"], lsuffix="1", rsuffix="2", how="inner").dropna(); J["population"] = name
    store[(name, "J")] = J
    f = lambda d: spearmanr(d.gm1, d.gm2).statistic - spearmanr(d.gx1, d.gx2).statistic
    bs = [f(J.iloc[rng.integers(0, len(J), len(J))]) for _ in range(2000)]
    prs.append({"population": name, "rho_maj": spearmanr(J.gm1, J.gm2).statistic, "rho_mech": spearmanr(J.gx1, J.gx2).statistic,
                "drop": f(J), "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5), "funds": len(J)})
# pooled attenuation on within-population ranks
Jall = pd.concat([store[(n, "J")] for n, _ in POPS])
R = Jall.groupby("population")[["gm1", "gm2", "gx1", "gx2"]].rank(pct=True); R["population"] = Jall.population.values
pf = lambda d: np.corrcoef(d.gm1, d.gm2)[0, 1] - np.corrcoef(d.gx1, d.gx2)[0, 1]
bs = []
for _ in range(2000):
    d = pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for _, x in R.groupby("population")]); bs.append(pf(d))
prs.append({"population": "pooled (within-population ranks)", "rho_maj": np.corrcoef(R.gm1, R.gm2)[0, 1], "rho_mech": np.corrcoef(R.gx1, R.gx2)[0, 1],
            "drop": pf(R), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "funds": len(R)})
# rank probabilities: long-only last by raw accuracy and first by gain over majority, fund x quarter bootstrap
probs = []
for win in ["main", "identical"]:
    r2 = np.random.default_rng(2); hits = {"lo_last_raw": 0, "lo_first_gain": 0, "both": 0}
    for _ in range(2000):
        raw, gain = {}, {}
        for n, _ in POPS:
            Mx, Nx = store[(n, win, "cells")]; d = draw(Mx, Nx, r2); raw[n] = d["c_X"]; gain[n] = d["c_X"] - d["c_maj"]
        last = min(raw, key=raw.get) == "long-only managers"; first = max(gain, key=gain.get) == "long-only managers"
        hits["lo_last_raw"] += last; hits["lo_first_gain"] += first; hits["both"] += last and first
    probs.append({"window": win, **{k: v / 2000 for k, v in hits.items()}})
pd.DataFrame(lad).to_csv(ROOT / "experiments" / "ladder.csv", index=False)
K = pd.DataFrame(rk)
for c in ["raw_acc", "gain_maj", "gain_mech", "ll_gain", "gain_maj_H1", "gain_maj_H2", "raw_H1", "raw_H2"]:
    K["rank_" + c] = K.groupby("window")[c].rank(ascending=False).astype(int)
K.to_csv(ROOT / "experiments" / "ladder_ranks.csv", index=False)
pd.DataFrame(probs).to_csv(ROOT / "experiments" / "ladder_rankprob.csv", index=False)
pd.DataFrame(prs).to_csv(ROOT / "experiments" / "ladder_persistence.csv", index=False)
print(pd.DataFrame(lad).round(2).to_string(index=False)); print(K.round(2).to_string(index=False))
print(pd.DataFrame(probs).to_string(index=False)); print(pd.DataFrame(prs).round(2).to_string(index=False))
