"""Pre-specified (STATUS.md 2026-12-24, R19): hedge-fund purity, corporate events, no revisable inputs, calendar-block bootstrap.
Usage: python src/audit_checks.py <population>|summary -> experiments/audit_checks_<population>.csv, audit_checks.csv"""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
src = open(Path(__file__).with_name("ladder.py")).read()
exec(src[:src.find("lad, rk, prs, store = [], [], [], {}")])
if sys.argv[1] == "summary":
    R = pd.concat([pd.read_csv(ROOT / "experiments" / f"audit_checks_{s}.csv") for _, s in POPS]); R.to_csv(ROOT / "experiments" / "audit_checks.csv", index=False)
    print(R.round(2).to_string(index=False)); sys.exit()
P["num_threads"] = 2; smp = sys.argv[1]; name = {s: n for n, s in POPS}[smp]
T, suf = prep(smp); tr_end, va_end = map(pd.Timestamp, MAIN.get(smp, ("2020-12-31", "2021-12-31")))
H = LADDER["H"]; X = LADDER["M"] + [f for f in B.FEATURES if f in T.columns and f not in LADDER["M"]]
NOV = [f for f in X if f not in ("ret_lag1", "mom4_lag1", "drift", "epu_lag1")]
# (b) flags
L = pd.read_parquet(ROOT / "data" / f"processed{suf}" / "labels.parquet"); L = L[L.shares_prev > 0].copy()
N = pd.read_parquet(ROOT / "data" / "processed" / "implied_prices.parquet", columns=["period", "cusip", "n_holders"])
N = N[N.period.dt.is_quarter_end].pivot_table(index="period", columns="cusip", values="n_holders").sort_index()
per = pd.date_range(N.index.min(), N.index.max(), freq="QE"); N = N.reindex(per); prev = N.shift(1)
drop = (N.fillna(0) <= 0.2 * prev) & prev.notna() & (N.notna().any(axis=1).to_numpy()[:, None]); drop = drop.stack(); drop = drop[drop]
gone = pd.DataFrame(drop.index.tolist(), columns=["period", "cusip"]).assign(gone=True)
L["ratio"] = L.shares / L.shares_prev_adj; c = L[(L.shares > 0) & ((L.ratio - 1).abs() > 0.002)].assign(k=lambda d: (np.log(d.ratio) / 0.002).round())
same = c.groupby(["period", "cusip", "k"]).size().groupby(["period", "cusip"]).max().rename("same").reset_index()
cnt = L.groupby(["period", "cusip"]).size().rename("n").reset_index()
same = same.merge(cnt, on=["period", "cusip"]); same = same[(same.same >= 3) & (same.same >= same.n / 2)][["period", "cusip"]].assign(common=True)
T = T.merge(gone, on=["period", "cusip"], how="left").merge(same, on=["period", "cusip"], how="left").merge(L[["fund", "period", "cusip", "split_factor"]].drop_duplicates(["fund", "period", "cusip"]), on=["fund", "period", "cusip"], how="left")
T["gone"] = T.gone.notna(); T["common"] = T.common.notna(); T["split"] = T.split_factor.fillna(1) != 1; T["event"] = T.gone | T.common | T.split
rows = []
def models(D, sets):
    tr, va, te = D[D.period <= tr_end], D[(D.period > tr_end) & (D.period <= va_end)], D[D.period > va_end].copy()
    te["maj"] = (te.fund.map(tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax())).fillna(1) == te.y).astype(float)
    for k, F in sets.items(): te[k] = (fit(tr, va, te, F).argmax(1) == te.y).astype(float)
    return te
def report(check, te, ks=("H", "X"), extra=None):
    qs = np.sort(te.q.unique()); nq = len(qs); fu = te.fund.unique(); r = np.random.default_rng(0)
    M = {k: te.pivot_table(index="fund", columns="q", values=k, aggfunc="sum").reindex(index=fu, columns=qs).fillna(0).to_numpy() for k in ("maj",) + tuple(ks)}
    C = te.pivot_table(index="fund", columns="q", values="maj", aggfunc="size").reindex(index=fu, columns=qs).fillna(0).to_numpy()
    def g(wf, wq):
        d = C @ wq; ok = (d > 0) & (wf > 0); a = {k: 100 * np.sum(wf[ok] * (m @ wq)[ok] / d[ok]) / wf[ok].sum() for k, m in M.items()}; return {k: a[k] - a["maj"] for k in ks}
    one = np.ones(nq); e = g(np.ones(len(fu)), one); wF = [np.bincount(r.integers(0, len(fu), len(fu)), minlength=len(fu)) for _ in range(2000)]
    blk = [np.bincount(((r.integers(0, nq, -(-nq // 4))[:, None] + np.arange(4)) % nq).ravel()[:nq], minlength=nq) for _ in range(2000)]
    bf = pd.DataFrame([g(w, one) for w in wF]); bb = pd.DataFrame([g(w, b) for w, b in zip(wF, blk)])
    if "H" in ks and "X" in ks:
        for d in (e, bf, bb): d["H/X"] = 100 * d["H"] / d["X"]
    if "X" in ks and "NOV" in ks:
        for d in (e, bf, bb): d["NOV - X"] = d["NOV"] - d["X"]
    for k in e: rows.append({"population": name, "check": check, "measure": k, "value": e[k], "lo": bf[k].quantile(.025), "hi": bf[k].quantile(.975), "block_lo": bb[k].quantile(.025), "block_hi": bb[k].quantile(.975), "funds": len(fu), "rows": len(te)})
te = models(T, {"H": H, "X": X, "NOV": NOV}); report("all", te, ("H", "X", "NOV"))
if smp == "adv":
    ap = ROOT / "data" / "processed" / "adv_hedge_advisers.csv"
    if not ap.exists():  # needs the SEC Form ADV bulk files in data/raw/adv/extracted/
        sys.path.insert(0, str(ROOT / "src")); import build_fund_list_adv; build_fund_list_adv.adv_advisers().to_csv(ap, index=False)
    A = pd.read_csv(ap); Fl = pd.read_csv(ROOT / "data" / "fund_list_adv.csv")
    A["k"] = A.adviser.str.upper().str.strip(); Fl["k"] = Fl.note.str.extract(r"^ADV (.*?); hedge GAV")[0].str.upper().str.strip()
    pu = Fl.merge(A.drop_duplicates("k")[["k", "hedge_of_raum"]], on="k", how="left").set_index("fund").hedge_of_raum
    te["pur"] = te.fund.map(pu); print("purity unmatched funds:", te[te.pur.isna()].fund.nunique(), "quartiles", te.groupby("fund").pur.first().quantile([.25, .5, .75]).round(2).tolist())
    for c_ in (0.5, 0.75, 0.9): report(f"purity>={c_}", te[te.pur >= c_])
t = T[T.period > va_end]; 
for k in ("gone", "common", "split", "event"): rows.append({"population": name, "check": "flag share of test rows %", "measure": k, "value": 100 * t[k].mean(), "rows": int(t[k].sum())})
report("no events", models(T[~T.event], {"H": H, "X": X}))
pd.DataFrame(rows).to_csv(ROOT / "experiments" / f"audit_checks_{smp}.csv", index=False); print(smp, "done")
