"""Out-of-sample RQ3 on the frozen 2026Q3 quarter (pre-specified STATUS.md 2026-12-15, item R).
Model and predictions as holdout_eval.py (frozen at efff73e). Window: 2026-09-30 to each fund's
first 2026Q3 13F filing date, capped at 45 days. Matched benchmark: size x momentum terciles
(size = universe rank at 2026-06-30, momentum = 2025-09-30..2026-09-30 return). Primary:
hand-picked sells spread (predicted minus surprise sells). 95% CI: fund bootstrap, 5000 draws.
Output: experiments/rq3_holdout_2026q3.csv"""
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QEND, MOM0, CAP = pd.Timestamp("2026-09-30"), pd.Timestamp("2025-09-30"), pd.Timestamp("2026-11-14")
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
rows = []
for sname, base in [("hand-picked", "main"), ("Form ADV", "adv")]:
    os.environ["SAMPLE"] = f"{base}ho"
    sys.path.insert(0, str(ROOT / "src"))
    for k in [m for m in sys.modules if m in ("baselines", "sample")]:
        del sys.modules[k]
    import baselines as B
    D = ROOT / "data" / f"processed_{base}ho"
    T = pd.read_parquet(D / "features.parquet")
    tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
    ho = T[T.period == QEND].copy()
    m = lgb.train(P, lgb.Dataset(tr[B.FEATURES], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[B.FEATURES], va.y, categorical_feature=["fund_id"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    ho["correct"] = m.predict(ho[B.FEATURES], num_iteration=m.best_iteration).argmax(1) == ho.y
    H = pd.read_parquet(D / "holdings.parquet", columns=["fund", "period", "filed"])
    first = H[H.period == QEND].assign(filed=lambda d: pd.to_datetime(d.filed)).groupby("fund")["filed"].min()
    ho["end"] = ho.fund.map(first).fillna(QEND + pd.Timedelta(days=45)).clip(upper=CAP)
    cm = pd.read_parquet(D / "cusip_map.parquet")
    cm = cm[cm.listed_us.astype(bool) & cm.ticker.notna()].drop_duplicates("cusip")
    cmap = cm.set_index("cusip")["ticker"].str.replace("/", "-").str.replace(" ", "-")
    px = pd.read_parquet(D / "prices_daily_ext.parquet", columns=["date", "ticker", "adj_close"]).dropna()
    W = px.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    at = lambda d: W.loc[:d].ffill().iloc[-1]
    U = pd.read_parquet(D / "universe.parquet", columns=["period", "cusip", "rank"])
    U = U[U.period == U.period.max()].assign(ticker=lambda d: d.cusip.map(cmap)).dropna(subset=["ticker"])
    U = U[U.ticker.isin(W.columns)].copy()
    U["mom"] = U.ticker.map(at(QEND) / at(MOM0) - 1)
    t3 = lambda x: pd.qcut(x.rank(method="first"), 3, labels=False)
    U["size3"] = t3(U["rank"]); U = U.dropna(subset=["mom"]); U["mom3"] = t3(U["mom"])
    ho["ticker"] = ho.cusip.map(cmap)
    ho = ho.merge(U.drop_duplicates("ticker")[["ticker", "size3", "mom3"]], on="ticker", how="left")
    p0 = at(QEND); ho["ret"] = np.nan; ho["raw"] = np.nan
    for end, g in ho.groupby("end"):
        r = at(end) / p0 - 1
        U["r"] = U.ticker.map(r); cell = U.groupby(["size3", "mom3"])["r"].mean()
        rr = g.ticker.map(r)
        bench = [cell.get((a, b), np.nan) for a, b in zip(g.size3, g.mom3)]
        ho.loc[g.index, "ret"] = rr - np.asarray(bench, float)
        ho.loc[g.index, "raw"] = rr - U["r"].mean()
    ho = ho[ho.y != 1]
    funds = ho.fund.unique(); rng = np.random.default_rng(13)
    draws = [rng.choice(funds, len(funds)) for _ in range(5000)]
    grp = {f: g for f, g in ho.groupby("fund")}

    def spreads(d, col):
        s, b = d[d.y == 0].dropna(subset=[col]), d[d.y == 2].dropna(subset=[col])
        st = d.dropna(subset=[col]).groupby("cusip").agg(ps=("correct", "mean"), n=("correct", "size"), r=(col, "mean"))
        st = st[st.n >= 2]
        k = pd.qcut(st.ps.rank(method="first"), 5, labels=False) if len(st) >= 5 else None
        return {"sells": s[s.correct][col].mean() - s[~s.correct][col].mean(),
                "buys": b[~b.correct][col].mean() - b[b.correct][col].mean(),
                "stocks": (st[k == 0].r.mean() - st[k == 4].r.mean()) if k is not None else np.nan}
    for col, lab in [("ret", "matched"), ("raw", "average-stock")]:
        est = spreads(ho, col)
        bs = [spreads(pd.concat([grp[f] for f in d]), col) for d in draws[:2000 if col == "raw" else 5000]]
        for t in ("sells", "buys", "stocks"):
            v = np.array([x[t] for x in bs]); v = v[~np.isnan(v)]
            rows.append({"sample": sname, "benchmark": lab, "test": t, "spread_pct": 100 * est[t],
                         "lo": 100 * np.percentile(v, 2.5), "hi": 100 * np.percentile(v, 97.5),
                         "p_two_sided": min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())),
                         "trades": int(ho[col].notna().sum()), "funds": len(funds),
                         "primary": sname == "hand-picked" and lab == "matched" and t == "sells"})
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / "rq3_holdout_2026q3.csv", index=False)
