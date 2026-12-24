"""Locked models for the untouched-quarter tests (STATUS.md 2026-12-24, R21; docs/prereg_2026Q4.md).
Usage: python src/locked_test.py freeze               -> benchmark/locked/<sample>_<model>.txt.gz, meta.json (refuses to overwrite)
       python src/locked_test.py score 2026-09-30 [suffix, default ho] -> experiments/locked_<period>.csv"""
import sys, json, gzip, hashlib
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; LOCK = ROOT / "benchmark" / "locked"
_s = open(Path(__file__).with_name("ladder.py")).read(); exec(_s[:_s.find("lad, rk, prs, store = [], [], [], {}")])
NAMES = {"adv": "Form ADV hedge funds", "main": "hand-picked hedge funds"}; P["num_threads"] = 6; P["deterministic"] = True; P["force_row_wise"] = True
def load(smp, suffix):
    codes = pd.read_parquet(ROOT / "data" / f"processed_{smp}{suffix}" / "features.parquet", columns=["fund", "fund_id"]).drop_duplicates()
    T, _ = prep(smp + suffix); return T.drop(columns="fund_id").merge(codes, on="fund", how="left", validate="m:1")
def sha(p): return hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest()
if sys.argv[1] == "freeze":
    if (LOCK / "meta.json").exists(): sys.exit("already locked: benchmark/locked/meta.json exists")
    LOCK.mkdir(parents=True, exist_ok=True); meta = {}
    for smp in NAMES:
        T = load(smp, "ho"); tr, va = T[T.period <= "2020-12-31"], T[(T.period > "2020-12-31") & (T.period <= "2021-12-31")]
        X = LADDER["M"] + [f for f in B.FEATURES if f in T.columns and f not in LADDER["M"]]; d = {}
        for k, F in {"published": list(B.FEATURES), "H": LADDER["H"], "M": LADDER["M"], "X": X}.items():
            m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000, valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])], callbacks=[lgb.early_stopping(100, verbose=False)])
            p = LOCK / f"{smp}_{k}.txt.gz"; p.write_bytes(gzip.compress(m.model_to_string(num_iteration=m.best_iteration).encode(), mtime=0)); d[k] = {"features": F, "sha256": sha(p)}
        meta[smp] = {"models": d, "majority": {f: int(v) for f, v in tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax()).items()},
                     "fallback": int(tr.y.value_counts().idxmax()), "fund_id": {f: int(v) for f, v in T.drop_duplicates("fund").set_index("fund").fund_id.items()}}
    (LOCK / "meta.json").write_text(json.dumps(meta, indent=1)); print("locked"); sys.exit()
meta = json.loads((LOCK / "meta.json").read_text()); per = pd.Timestamp(sys.argv[2]); suffix = sys.argv[3] if len(sys.argv) > 3 else "ho"; rows = []
for smp, name in NAMES.items():
    T = load(smp, suffix); te = T[T.period == per].copy(); mt = meta[smp]; assert len(te), "no rows for this quarter"
    te["fund_id"] = te.fund.map(mt["fund_id"]); assert te.fund_id.notna().all(); te["fund_id"] = te.fund_id.astype(int)
    te["maj"] = (te.fund.map(mt["majority"]).fillna(mt["fallback"]) == te.y) * 100.0; K = list(mt["models"])
    for k in K:
        p = LOCK / f"{smp}_{k}.txt.gz"; assert sha(p) == mt["models"][k]["sha256"], f"{p.name} was changed"
        te[k] = (lgb.Booster(model_str=gzip.decompress(p.read_bytes()).decode()).predict(te[mt["models"][k]["features"]]).argmax(1) == te.y) * 100.0
    G = te.groupby("fund")[["maj", *K]].sum(); n = te.groupby("fund").size().to_numpy(); D = G[K].sub(G.maj, axis=0).to_numpy(); r = np.random.default_rng(0)
    I = [np.arange(len(n))] + [r.integers(0, len(n), len(n)) for _ in range(2000)]
    for wn, f in (("fund mean", lambda i: (D[i] / n[i][:, None]).mean(0)), ("row-pooled", lambda i: D[i].sum(0) / n[i].sum())):
        Q = pd.DataFrame([f(i) for i in I], columns=K); Q["M - H"] = Q.M - Q.H; Q["X - M"] = Q.X - Q.M; Q["H/X %"] = 100 * Q.H / Q.X
        for c in Q: rows.append(dict(population=name, period=str(per.date()), weighting=wn, measure=c, value=Q[c][0], lo=Q[c][1:].quantile(.025), hi=Q[c][1:].quantile(.975), funds=len(n), rows=int(n.sum())))
R = pd.DataFrame(rows); R.to_csv(ROOT / "experiments" / f"locked_{per.date()}.csv", index=False); print(R.round(2).to_string(index=False))
