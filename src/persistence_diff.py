"""Pre-specified (STATUS.md 2026-12-23, R15a-c): paired CI of shared-minus-disjoint persistence; simulation calibrated on the
real baselines; persistence when the two test halves are scored by models trained on disjoint quarters.
Writes experiments/persistence_diff.csv, persistence_calib.csv."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("lad, rk, prs, store = [], [], [], {}")])  # POPS, MAIN, HALF, prep, fit
J = []
for name, smp in POPS:
    T, suf = prep(smp)
    tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    te = te.merge(Pp[["fund", "cusip", "period", "pred_lightgbm", "pred_majority"]], on=["fund", "cusip", "period"], validate="1:1").reset_index(drop=True)
    trq = sorted(tr.period.unique()); k = 3 if smp.startswith("nport") else 4; w = trq[-2 * k:]
    F = [f for f in B.FEATURES if f in T.columns]; F += [] if "fund_id" in F else ["fund_id"]
    cut = trq[len(trq) // 2]
    te["pA"] = fit(tr[tr.period < cut], va, te, F).argmax(1); te["pB"] = fit(tr[tr.period >= cut], va, te, F).argmax(1)
    wmaj = lambda q: tr[tr.period.isin(q)].groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
    m1, m2 = wmaj(w[:k]), wmaj(w[k:])
    c = lambda d, p: (p == d.y).groupby(d.fund).mean() * 100
    D = {}
    for h, d in [("1", te[te.period <= HALF]), ("2", te[te.period > HALF])]:
        D["mod" + h] = c(d, d.pred_lightgbm); D["pA" + h] = c(d, d.pA); D["pB" + h] = c(d, d.pB); D["full" + h] = c(d, d.pred_majority)
        D["w1" + h] = c(d, d.fund.map(m1)); D["w2" + h] = c(d, d.fund.map(m2))
        D["top" + h] = d.groupby("fund").y.agg(lambda s: s.value_counts(normalize=True).max()) * 100
    D = pd.DataFrame(D)
    has = D.index.isin(m1.index) & D.index.isin(m2.index); D = D[has].dropna(); D["population"] = name; J.append(D)
    print(name, len(D), flush=True)
A = pd.concat(J); A.to_csv(ROOT / "experiments" / "persistence_diff_funds.csv"); pop = A.population.to_numpy(); idx = [np.flatnonzero(pop == n) for n, _ in POPS]


def pooled(x, y, sel=None):  # Pearson of within-population percentile ranks, as persistence.py
    return np.corrcoef(x, y)[0, 1]


rk = lambda v: pd.Series(np.asarray(v)).groupby(pop).rank(pct=True).to_numpy()
pairs = lambda a1, a2: {"full": [(rk(a1 - A.full1), rk(a2 - A.full2))],
                        "matched": [(rk(a1 - A.w11), rk(a2 - A.w12)), (rk(a1 - A.w21), rk(a2 - A.w22))],
                        "disjoint": [(rk(a1 - A.w11), rk(a2 - A.w22)), (rk(a1 - A.w21), rk(a2 - A.w12))],
                        "best": [(rk(a1 - A.top1), rk(a2 - A.top2))]}
est = lambda P, s=slice(None): {k: np.mean([np.corrcoef(x[s], y[s])[0, 1] for x, y in v]) for k, v in P.items()}
SETS = {"published model": pairs(A.mod1, A.mod2), "separate models": pairs(A.pA1, A.pB2), "one half-window model": None}
pa, pb = pairs(A.pA1, A.pA2), pairs(A.pB1, A.pB2)
SETS["one half-window model"] = {k: pa[k] + pb[k] for k in pa}
g = np.random.default_rng(0); draws = [np.concatenate([i[g.integers(0, len(i), len(i))] for i in idx]) for _ in range(2000)]
rows = []; bsets = {}
for lab, P in SETS.items():
    e = est(P); bs = pd.DataFrame([est(P, s) for s in draws]); bsets[lab] = bs
    for d in (e, bs): d["full - disjoint"] = d["full"] - d["disjoint"]; d["matched - disjoint"] = d["matched"] - d["disjoint"]
    for k in e: rows.append({"model": lab, "measure": k, "value": e[k], "lo": bs[k].quantile(.025), "hi": bs[k].quantile(.975), "funds": len(A)})
# R16: same without the N-PORT families, whose funds are already in the N-PORT population (ranks are within population)
nof = np.flatnonzero(pop != "N-PORT fund families"); keep = [i for i in idx if pop[i[0]] != "N-PORT fund families"]
g = np.random.default_rng(0); draws = [np.concatenate([i[g.integers(0, len(i), len(i))] for i in keep]) for _ in range(2000)]
for lab in ("published model", "separate models"):
    e = est(SETS[lab], nof); bs = pd.DataFrame([est(SETS[lab], s) for s in draws])
    for d in (e, bs): d["full - disjoint"] = d["full"] - d["disjoint"]; d["matched - disjoint"] = d["matched"] - d["disjoint"]
    for k in e: rows.append({"model": lab + ", no families", "measure": k, "value": e[k], "lo": bs[k].quantile(.025), "hi": bs[k].quantile(.975), "funds": len(nof)})
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / "persistence_diff.csv", index=False); print(R.round(3).to_string(index=False))
# calibrated simulation: only model skill is simulated, baselines are the realized ones
s1, s2 = (A.mod1 - A.top1).to_numpy(), (A.mod2 - A.top2).to_numpy()
mu1, mu2, sd1, sd2 = [pd.Series(v).groupby(pop).transform(f).to_numpy() for v, f in [(s1, "mean"), (s2, "mean"), (s1, "std"), (s2, "std")]]
g = np.random.default_rng(1); rows = []
for rho in (0.0, 0.3, 0.6):
    V = []
    for _ in range(1000):
        z = g.multivariate_normal([0, 0], [[1, rho], [rho, 1]], len(A))
        V.append(est(pairs(A.top1 + mu1 + sd1 * z[:, 0], A.top2 + mu2 + sd2 * z[:, 1])))
    V = pd.DataFrame(V); V["full - disjoint"] = V["full"] - V["disjoint"]; V["matched - disjoint"] = V["matched"] - V["disjoint"]
    for k in V: rows.append({"rho": rho, "measure": k, "mean": V[k].mean(), "lo": V[k].quantile(.025), "hi": V[k].quantile(.975)})
C = pd.DataFrame(rows); C.to_csv(ROOT / "experiments" / "persistence_calib.csv", index=False); print(C.round(3).to_string(index=False))
