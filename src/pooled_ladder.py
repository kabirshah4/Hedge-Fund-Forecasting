"""Post hoc (STATUS.md R20): the accuracy ladder with every position weighted equally instead of every fund.
Usage: python src/pooled_ladder.py <population>|summary -> experiments/pooled_ladder_<population>.csv, pooled_ladder.csv"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
_s = open(Path(__file__).with_name("ladder.py")).read(); exec(_s[:_s.find("lad, rk, prs, store = [], [], [], {}")])
if sys.argv[1] == "summary":
    R = pd.concat([pd.read_csv(ROOT / "experiments" / f"pooled_ladder_{s}.csv") for _, s in POPS]); R.to_csv(ROOT / "experiments" / "pooled_ladder.csv", index=False); print(R.round(2).to_string(index=False)); sys.exit()
P["num_threads"] = 2; smp = sys.argv[1]; name = {s: n for n, s in POPS}[smp]
T, suf = prep(smp); tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
tr, va, te = T[T.period <= tr_end], T[(T.period > tr_end) & (T.period <= va_end)], T[T.period > va_end].copy()
H = LADDER["H"]; M = LADDER["M"]; X = M + [f for f in B.FEATURES if f in T.columns and f not in M]
POS = [f for f in X if f in ("log_weight", "rank_in_fund", "wdev", "rel_rank", "age", "holding_age", "weight")]
FUND = [f for f in X if f.startswith("fund_") and f != "fund_id"] + [f for f in X if f in ("n_holdings", "turnover_lag1")]
SETS = {"H": H, "M": M, "X": X, "H+position": H + POS, "H+fund-level": H + [f for f in FUND if f not in H], "H+other": H + [f for f in X if f not in H + POS + FUND]}
print(smp, {k: [f for f in v if f not in H] for k, v in SETS.items()})
maj = tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax()); te["maj"] = (te.fund.map(maj).fillna(1) == te.y) * 100.0
rows = []
for sd in (7, 1, 2):
    P["seed"] = sd
    for k, F in SETS.items(): te[k] = (fit(tr, va, te, F).argmax(1) == te.y) * 100.0
    G = te.groupby("fund")[["maj", *SETS]].sum(); n = te.groupby("fund").size(); K = list(SETS); D = (G[K].sub(G.maj, axis=0)).to_numpy(); n = n.to_numpy()
    def est(i): e = D[i].sum(0) / n[i].sum(); q = (D[i] / n[i][:, None]).mean(0); return e, q
    r = np.random.default_rng(0); I = [r.integers(0, len(n), len(n)) for _ in range(2000)]; full = est(np.arange(len(n))); bs = [est(i) for i in I]
    big = np.argsort(-n)[:10]
    for w, wn in enumerate(("row-pooled", "fund mean")):
        E = dict(zip(K, full[w])); Bb = pd.DataFrame([b[w] for b in bs], columns=K)
        for d in (E, Bb): d["M - H"] = d["M"] - d["H"]; d["X - M"] = d["X"] - d["M"]; d["H/X %"] = 100 * d["H"] / d["X"]; d["M/X %"] = 100 * d["M"] / d["X"]
        for k in E: rows.append(dict(population=name, seed=sd, weighting=wn, measure=k, value=E[k], lo=Bb[k].quantile(.025), hi=Bb[k].quantile(.975), top10_rows_pct=100 * n[big].sum() / n.sum()))
pd.DataFrame(rows).to_csv(ROOT / "experiments" / f"pooled_ladder_{smp}.csv", index=False)
