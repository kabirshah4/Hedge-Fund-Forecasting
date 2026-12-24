"""Pre-specified (STATUS.md 2026-12-24, R20): how concentrated the headline gain is, and whether persistence survives controlling for the
funds' action mix. Usage: python src/audit_holes.py -> experiments/audit_holes_gain.csv, audit_holes_persistence.csv"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
_s = open(Path(__file__).with_name("ladder.py")).read(); exec(_s[:_s.find("lad, rk, prs, store = [], [], [], {}")])
P["num_threads"] = 6; rows = []
def ci(v, stat=np.mean, n=2000):
    r = np.random.default_rng(0); v = np.asarray(v); b = [stat(v[r.integers(0, len(v), len(v))]) for _ in range(n)]; return np.percentile(b, [2.5, 97.5])
def trim(v): v = np.sort(v); k = int(0.1 * len(v)); return v[k:len(v) - k].mean()
for name, smp in POPS:
    T, suf = prep(smp); tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    te = T[T.period > va_end].copy(); te["h"] = fit(T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], te, LADDER["H"]).argmax(1)
    Q = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet", columns=["fund", "cusip", "period", "y", "pred_majority", "pred_lightgbm"])
    Q = Q.merge(te[["fund", "cusip", "period", "h"]], on=["fund", "cusip", "period"], validate="1:1")
    for c, p in (("x", "pred_lightgbm"), ("m", "pred_majority"), ("h", "h")): Q["c" + c] = (Q[p] == Q.y) * 100.0
    G = Q.groupby("fund").agg(n=("y", "size"), x=("cx", "sum"), m=("cm", "sum"), h=("ch", "sum")); G["g"] = (G.x - G.m) / G.n; v = G.g
    def add(k, val, lo=np.nan, hi=np.nan, n=len(G)): rows.append(dict(population=name, check=k, value=val, lo=lo, hi=hi, funds=n))
    add("all", v.mean(), *ci(v)); w = v.drop(v.idxmax()); add("without largest gain", w.mean(), *ci(w), len(w))
    loo = (v.sum() - v) / (len(v) - 1); add("leave-one-out range", v.mean(), loo.min(), loo.max())
    for k in (100, 500): u = v[G.n >= k]; add(f"funds with >= {k} rows", u.mean(), *ci(u), len(u))
    add("trimmed 10%", trim(v), *ci(v, trim)); add("median", v.median(), *ci(v, np.median))
    A = G[["n", "x", "m", "h"]].to_numpy(); pg = lambda a: (a[:, 1].sum() - a[:, 2].sum()) / a[:, 0].sum(); pr = lambda a: 100 * (a[:, 3].sum() - a[:, 2].sum()) / (a[:, 1].sum() - a[:, 2].sum())
    add("row-pooled gain", pg(A), *ci(A, pg)); add("row-pooled past-actions share %", pr(A), *ci(A, pr))
    add("% funds gaining", 100 * (v > 0).mean()); add("% funds losing", 100 * (v < 0).mean()); add("rows of largest-gain fund", G.n[v.idxmax()]); add("largest gain", v.max())
    print(name, v.idxmax(), flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / "audit_holes_gain.csv", index=False); print(pd.DataFrame(rows).round(2).to_string(index=False))
# (b)
sys.argv = ["x", "summary"]; _p = open(Path(__file__).with_name("persistence_cross.py")).read(); exec(_p[_p.index("A = pd.concat("):_p.index("X = pairs()")].replace("rk = lambda", "rk = lambda"), globals()) if "SPL" in globals() else exec("SPL = range(5)\n" + _p[_p.index("A = pd.concat("):_p.index("X = pairs()")], globals())
NS = lambda sk=None: pairs(sk)["nothing shared"]; top = [rk(A["top_1"]), rk(A["top_2"])]; Z0 = np.column_stack([np.ones(len(A)), *top])
def partial(v, s):  # within-population ranks, both halves' largest-class share (linear and squared) removed
    Z = np.column_stack([Z0[s], Z0[s][:, 1:] ** 2]); M = np.linalg.pinv(Z); f = lambda y: y[s] - Z @ (M @ y[s])
    return np.mean([np.corrcoef(f(x), f(y))[0, 1] for x, y in v])
raw = lambda v, s: np.mean([np.corrcoef(x[s], y[s])[0, 1] for x, y in v])
X = NS(); g = np.random.default_rng(0); al = np.arange(len(A)); B_ = [np.concatenate([i[g.integers(0, len(i), len(i))] for i in idx]) for _ in range(1000)]
acc = {h: np.mean([A[f"m{m}_{sp}_{h}"] for m in (1, 2) for sp in SPL], axis=0) - A[f"top_{h}"] for h in "12"}
ter = {h: pd.Series(rk(A[f"top_{h}"])).map(lambda u: min(int(u * 3), 2)).to_numpy() for h in "12"}
key = {h: [f"{a}|{b}" for a, b in zip(pop, ter[h])] for h in "12"}
mu, sd = [{h: pd.Series(np.asarray(acc[h])).groupby(key[h]).transform(f).to_numpy() for h in "12"} for f in ("mean", "std")]
N = [NS({h: mu[h] + sd[h] * g.standard_normal(len(A)) for h in "12"}) for _ in range(300)]
out = []
for k, f in (("raw", raw), ("controlling for action mix", partial)):
    b = [f(X, s) for s in B_]; n = [f(v, al) for v in N]
    out.append(dict(measure=k, value=f(X, al), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), null=np.mean(n), null_lo=np.percentile(n, 2.5), null_hi=np.percentile(n, 97.5), funds=len(A)))
out.append(dict(measure="persistence of action mix itself", value=np.corrcoef(*top)[0, 1], funds=len(A)))
pd.DataFrame(out).to_csv(ROOT / "experiments" / "audit_holes_persistence.csv", index=False); print(pd.DataFrame(out).round(3).to_string(index=False))
