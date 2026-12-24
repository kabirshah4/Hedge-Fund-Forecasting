"""Pre-specified (STATUS.md 2026-12-24, R18a): crossed persistence design. For random splits of the training and validation quarters into
disjoint halves, test-half gains share the model, the baseline, both or nothing.
Usage: python src/persistence_cross.py <population>|summary -> experiments/persistence_cross_<population>.csv, persistence_cross.csv"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("lad, rk, prs, store = [], [], [], {}")])  # POPS, MAIN, HALF, P, prep
SPL = range(5)
if sys.argv[1] != "summary":
    P["num_threads"] = 2; smp = sys.argv[1]; name = {s: n for n, s in POPS}[smp]
    T, suf = prep(smp); tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].reset_index(drop=True)
    F = [f for f in B.FEATURES if f in T.columns]; F += [] if "fund_id" in F else ["fund_id"]
    h1 = (te.period <= HALF).to_numpy(); C = {}
    def halves(ok, k): 
        for h, s in [("1", h1), ("2", ~h1)]: C[k + "_" + h] = pd.Series(ok[s]).groupby(te.fund.to_numpy()[s]).mean() * 100
    for sp in SPL:
        r = np.random.default_rng(sp); q, v = [r.permutation(np.sort(x.period.unique())) for x in (tr, va)]
        for i in (0, 1):
            a, b = tr[tr.period.isin(q[i::2])], va[va.period.isin(v[i::2])]
            halves((fit(a, b, te, F).argmax(1) == te.y).to_numpy(), f"m{i + 1}_{sp}")
            bm = te.fund.map(a.groupby("fund").y.agg(lambda s: s.value_counts().idxmax()))
            halves(np.where(bm.isna(), np.nan, bm == te.y).astype(float), f"b{i + 1}_{sp}")
        print(smp, sp, flush=True)
    for h, s in [("1", h1), ("2", ~h1)]: C["top_" + h] = te[s].groupby("fund").y.agg(lambda x: x.value_counts(normalize=True).max()) * 100
    D = pd.DataFrame(C).dropna(); D.index.name = "fund"; D["population"] = name; D.to_csv(ROOT / "experiments" / f"persistence_cross_{smp}.csv"); sys.exit()
A = pd.concat([pd.read_csv(ROOT / "experiments" / f"persistence_cross_{s}.csv") for _, s in POPS]).reset_index(drop=True)
pop = A.population.to_numpy(); idx = [np.flatnonzero(pop == n) for n, _ in POPS]
rk = lambda v: pd.Series(np.asarray(v)).groupby(pop).rank(pct=True).to_numpy()
CELL = {"shared both": "1111", "separate baselines": "1112", "separate models": "1121", "nothing shared": "1122", "crossed": "1221"}  # m,b in half 1; m,b in half 2
sw = str.maketrans("12", "21")
def pairs(sk=None):
    g = lambda m, b, sp, h: rk((A[f"m{m}_{sp}_{h}"] if sk is None else A[f"top_{h}"] + sk[h]) - A[f"b{b}_{sp}_{h}"])
    return {c: [(g(k[0], k[1], sp, "1"), g(k[2], k[3], sp, "2")) for sp in SPL for k in (code, code.translate(sw))] for c, code in CELL.items()}
est = lambda X, s=slice(None): {c: np.mean([np.corrcoef(x[s], y[s])[0, 1] for x, y in v]) for c, v in X.items()}
X = pairs(); e = est(X); g = np.random.default_rng(0)
bs = pd.DataFrame([est(X, np.concatenate([i[g.integers(0, len(i), len(i))] for i in idx])) for _ in range(2000)])
for d in (e, bs):
    d["shared both - nothing shared"] = d["shared both"] - d["nothing shared"]; d["nothing shared - crossed"] = d["nothing shared"] - d["crossed"]
R = [{"kind": "estimate", "cell": c, "value": e[c], "lo": bs[c].quantile(.025), "hi": bs[c].quantile(.975), "funds": len(A)} for c in e]
for c, v in X.items():
    z = [np.mean([np.corrcoef(*v[2 * s + j])[0, 1] for j in (0, 1)]) for s in SPL]; R.append({"kind": "split range", "cell": c, "value": np.mean(z), "lo": min(z), "hi": max(z), "funds": len(A)})
for n, i in zip([n for n, _ in POPS], idx): R.append({"kind": "population", "cell": n, "value": est({"x": X["nothing shared"]}, i)["x"], "lo": np.nan, "hi": np.nan, "funds": len(i)})
acc = {h: np.mean([A[f"m{m}_{sp}_{h}"] for m in (1, 2) for sp in SPL], axis=0) - A[f"top_{h}"] for h in "12"}
mu, sd = [{h: pd.Series(acc[h]).groupby(pop).transform(f).to_numpy() for h in "12"} for f in ("mean", "std")]
N = pd.DataFrame([est({c: v for c, v in pairs({h: mu[h] + sd[h] * g.standard_normal(len(A)) for h in "12"}).items() if c in ("shared both", "nothing shared")}) for _ in range(300)])
for c in N: R.append({"kind": "null", "cell": c, "value": N[c].mean(), "lo": N[c].quantile(.025), "hi": N[c].quantile(.975), "funds": len(A)})
keep = [i for i in idx if pop[i[0]] != "N-PORT fund families"]; nof = np.concatenate(keep)  # post hoc: families' funds are already counted singly
b2 = pd.DataFrame([est(X, np.concatenate([i[g.integers(0, len(i), len(i))] for i in keep])) for _ in range(2000)]); e2 = est(X, nof)
for c in ("shared both", "nothing shared"): R.append({"kind": "no families", "cell": c, "value": e2[c], "lo": b2[c].quantile(.025), "hi": b2[c].quantile(.975), "funds": len(nof)})
R = pd.DataFrame(R); R.to_csv(ROOT / "experiments" / "persistence_cross.csv", index=False); print(R.round(3).to_string(index=False))
