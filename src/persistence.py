"""Pre-specified (STATUS.md 2026-12-17, P2): persistence of manager predictability, before/after mechanics and with
independent baselines; benchmark sensitivity of population rankings. Writes experiments/persistence.csv,
persistence_ranks.csv. Helpers from ladder.py."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import importlib.util, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("lad, rk, prs, store = [], [], [], {}")])  # POPS, MAIN, HALF, LADDER, prep, fit, rng
rows, J = [], []
for name, smp in POPS:
    T, suf = prep(smp)
    tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
    tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
    Pp = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "rq1_test_preds.parquet")
    te = te.merge(Pp[["fund", "cusip", "period", "pred_lightgbm", "pred_majority"]], on=["fund", "cusip", "period"], validate="1:1").reset_index(drop=True)
    te["pred_gm"] = fit(tr, va, te, LADDER["M"]).argmax(1)
    h1, h2 = te[te.period <= HALF], te[te.period > HALF]
    maj_h1 = h1.groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
    c = lambda d, col: (d[col] == d.y).groupby(d.fund).mean() * 100
    D = pd.DataFrame({"a1": c(h1, "pred_lightgbm") - c(h1, "pred_majority"), "a2": c(h2, "pred_lightgbm") - c(h2, "pred_majority"),
                      "c1": c(h1, "pred_lightgbm") - c(h1, "pred_gm"), "c2": c(h2, "pred_lightgbm") - c(h2, "pred_gm"),
                      "b2": c(h2, "pred_lightgbm") - (h2.fund.map(maj_h1) == h2.y).groupby(h2.fund).mean() * 100}).dropna()
    D["b1"] = D.a1
    trq = sorted(tr.period.unique()); k = 3 if smp.startswith("nport") else 4; w = trq[-2 * k:]
    wmaj = lambda q: tr[tr.period.isin(q)].groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
    m1, m2 = wmaj(w[:k]), wmaj(w[k:])
    g = lambda d, m: c(d, "pred_lightgbm") - (d.fund.map(m) == d.y).groupby(d.fund).mean() * 100
    D["d1"], D["d2"], D["e1"], D["e2"] = g(h1, m1), g(h2, m2), g(h1, m2), g(h2, m1)
    D["f1"], D["f2"], D["g1"], D["g2"] = D.e1, D.d2, D.d1, D.e2  # R14: shared baseline from ONE 4q window (matched length)
    D = D.dropna(); D["population"] = name; J.append(D)
    rho = lambda d, x: spearmanr(d[x + "1"], d[x + "2"]).statistic
    bs = [D.iloc[rng.integers(0, len(D), len(D))] for _ in range(2000)]
    for key, lab in [("a", "gain over training majority"), ("b", "gain over independent baselines"), ("c", "gain over mechanics G(M)"), ("d", "disjoint pretest baselines, forward"), ("e", "disjoint pretest baselines, swapped"), ("f", "shared matched-length baseline (later window)"), ("g", "shared matched-length baseline (earlier window)")]:
        v = [rho(d, key) for d in bs]; rows.append({"population": name, "measure": lab, "value": rho(D, key), "lo": np.nanpercentile(v, 2.5), "hi": np.nanpercentile(v, 97.5), "funds": len(D)})
    v = [rho(d, "a") - rho(d, "c") for d in bs]
    rows.append({"population": name, "measure": "drop (a) - (c)", "value": rho(D, "a") - rho(D, "c"), "lo": np.nanpercentile(v, 2.5), "hi": np.nanpercentile(v, 97.5), "funds": len(D)})
    print(pd.DataFrame(rows[-6:]).round(2).to_string(index=False), flush=True)
A = pd.concat(J)
A.to_csv(ROOT / "experiments" / "persistence_funds.csv")
R = A.groupby("population")[["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2", "e1", "e2", "f1", "f2", "g1", "g2"]].rank(pct=True); R["population"] = A.population.values
pr = lambda d, x: np.corrcoef(d[x + "1"], d[x + "2"])[0, 1]
grp = [x for _, x in R.groupby("population")]
bs = [pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for x in grp]) for _ in range(2000)]
for key, lab in [("a", "gain over training majority"), ("b", "gain over independent baselines"), ("c", "gain over mechanics G(M)"), ("d", "disjoint pretest baselines, forward"), ("e", "disjoint pretest baselines, swapped"), ("f", "shared matched-length baseline (later window)"), ("g", "shared matched-length baseline (earlier window)")]:
    v = [pr(d, key) for d in bs]; rows.append({"population": "pooled", "measure": lab, "value": pr(R, key), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5), "funds": len(R)})
v = [pr(d, "a") - pr(d, "c") for d in bs]
rows.append({"population": "pooled", "measure": "drop (a) - (c)", "value": pr(R, "a") - pr(R, "c"), "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5), "funds": len(R)})
P = pd.DataFrame(rows); P.to_csv(ROOT / "experiments" / "persistence.csv", index=False); print(P.round(2).to_string(index=False))
# benchmark sensitivity of population rankings
C = pd.read_csv(ROOT / "experiments" / "cross_population.csv").set_index("population")
N = pd.read_csv(ROOT / "experiments" / "ladder_nested.csv").set_index("population")
K = pd.DataFrame({"raw_pub": C.lightgbm_acc, "gain_pub": C.lightgbm_gain, "raw_nest": C.majority_acc + N.gmx, "gain_nest": N.gmx, "beyond_mech": N.extra})
for c in K.columns: K["rank_" + c] = K[c].rank(ascending=False).astype(int)
K["shift_pub"] = (K.rank_raw_pub - K.rank_gain_pub).abs(); K["shift_nest"] = (K.rank_raw_nest - K.rank_gain_nest).abs()
K.loc["SPEARMAN raw vs gain", ["raw_pub", "raw_nest"]] = [spearmanr(K.raw_pub.iloc[:5], K.gain_pub.iloc[:5]).statistic, spearmanr(K.raw_nest.iloc[:5], K.gain_nest.iloc[:5]).statistic]
K.to_csv(ROOT / "experiments" / "persistence_ranks.csv"); print(K.round(2).to_string())
