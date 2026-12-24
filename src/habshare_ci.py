"""Pre-specified (STATUS.md 2026-12-23, R13a): fund-bootstrap CI of the habit share H/X per population.
H = ladder.py habit model (fund id + last three actions), refit with identical code/settings, main window;
X = nested full model G(M+X) of ladder_nested.py (the denominator used in the paper). Share = mean_f(acc_H - acc_maj) / mean_f(acc_X - acc_maj).
Writes experiments/habshare_ci.csv."""
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
import baselines as B
ROOT = Path(__file__).resolve().parent.parent
POPS = [("Form ADV hedge funds", "adv"), ("hand-picked hedge funds", "main"), ("long-only managers", "longonly"),
        ("N-PORT funds", "nport"), ("N-PORT fund families", "nportparent")]
MAIN = {"nport": ("2021-06-30", "2021-12-31"), "nportparent": ("2021-06-30", "2021-12-31")}
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
H = ["fund_id", "last", "act_lag2", "act_lag3"]
M = H + ["fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
MX = M + [f for f in B.FEATURES if f not in M]


def fit(tr, va, te, F):
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(te[F], num_iteration=m.best_iteration).argmax(1)
rows = []
for name, smp in POPS:
    suf = "" if smp == "main" else f"_{smp}"
    T = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "features.parquet")
    T["ret_lag1"] = T.ret_lag1.fillna(0); g = T.groupby(["fund", "q"])
    T["book_ret"] = (T.weight * T.ret_lag1).groupby([T.fund, T.q]).transform("sum") / g.weight.transform("sum")
    T["drift"] = T.ret_lag1 - T.book_ret; T["wdev"] = T.log_weight - g.log_weight.transform("mean")
    T["rel_rank"] = T.rank_in_fund / T.n_holdings
    T["last"] = T.act_lag1.fillna(-1); T["fund_id"] = pd.factorize(T.fund)[0]
    tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    te = te.merge(Pp[["fund", "cusip", "period", "pred_majority"]], on=["fund", "cusip", "period"], validate="1:1").reset_index(drop=True)
    te["pH"] = fit(tr, va, te, H); te["pX"] = fit(tr, va, te, MX)
    for k, c in [("H", "pH"), ("X", "pX"), ("maj", "pred_majority")]:
        te[f"c_{k}"] = (te[c] == te.y).astype(float)
    g = te.groupby("fund")[["c_H", "c_X", "c_maj"]].mean() * 100
    h = (g.c_H - g.c_maj).to_numpy(); x = (g.c_X - g.c_maj).to_numpy()
    rng = np.random.default_rng(0); bs = []
    for _ in range(5000):
        i = rng.integers(0, len(h), len(h)); bs.append(h[i].mean() / x[i].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # R14b: fund x quarter two-way bootstrap of the same ratio
    S = te.groupby(["fund", "q"])[["c_H", "c_X", "c_maj"]].sum(); N = te.groupby(["fund", "q"]).size()
    fu, qu = te.fund.unique(), np.sort(te.q.unique()); fi = {f: i for i, f in enumerate(fu)}; qi = {q: i for i, q in enumerate(qu)}
    ia, ib = S.index.get_level_values(0).map(fi), S.index.get_level_values(1).map(qi)
    Mx = {c: np.zeros((len(fu), len(qu))) for c in S.columns}; Nn = np.zeros((len(fu), len(qu)))
    for c in S.columns: Mx[c][ia, ib] = S[c].to_numpy()
    Nn[ia, ib] = N.to_numpy(); r2 = np.random.default_rng(0); tw = []
    for _ in range(2000):
        wf = np.bincount(r2.integers(0, len(fu), len(fu)), minlength=len(fu)); wq = np.bincount(r2.integers(0, len(qu), len(qu)), minlength=len(qu))
        den = Nn @ wq; ok = (den > 0) & (wf > 0)
        A = {c: np.sum(wf[ok] * (Mx[c] @ wq)[ok] / den[ok]) / wf[ok].sum() for c in Mx}
        tw.append((A["c_H"] - A["c_maj"]) / (A["c_X"] - A["c_maj"]))
    tlo, thi = np.percentile(tw, [2.5, 97.5])
    rows.append({"population": name, "H": h.mean(), "X": x.mean(), "share": h.mean() / x.mean(), "lo": lo, "hi": hi, "tw_lo": tlo, "tw_hi": thi, "funds": len(h)})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / "habshare_ci.csv", index=False)
