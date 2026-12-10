"""Step 35: new positions (third review: the main target excludes initiations).

For every fund and quarter t in which the fund filed at t-1 and t, every
universe stock it did NOT hold at t-1 is a candidate; the label is 1 if the
fund holds it at t (a new position). Features use only data from t-1 or
earlier:
  stock   last-quarter return, four-quarter momentum, size rank
  peers   share of the other sample funds holding it at t-1, and share that
          opened it at t-1
  history whether the fund held it before (a re-entry) and quarters since exit
  fund    number of holdings and its rate of new positions at t-1, fund id
LightGBM (binary) is trained 2013Q3-2020Q4, validated on 2021 and tested on
2022Q1-2026Q2. Baselines: peer popularity alone, and "re-enter what you held".

Metrics per fund-quarter, averaged: AUC, and the hit rate among the k stocks
ranked highest, where k is the number of new positions the fund actually
opened (random expectation: the base rate).

Returns: within the test period, new positions the model gave a low
probability (bottom third within each fund-quarter's actual entries) versus
a high one, over the pre-disclosure window of rq3_v2.py, in excess of the
average universe stock; Newey-West over quarters.

Output: experiments*/entry_model.csv
Usage:  SAMPLE=main .venv/bin/python src/entry_model.py
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import build_features as BF
import build_labels as BL
import sample as SMP

PROC, EXP = SMP.PROC, SMP.EXP
TRAIN_END, VAL_END = pd.Timestamp(SMP.TRAIN_END), pd.Timestamp(SMP.VAL_END)
FEATS = ["ret_lag1", "mom4_lag1", "size_rank", "peer_hold", "peer_new", "held_before", "since_exit",
         "fund_n", "fund_new_rate", "fund_id"]


def panel() -> pd.DataFrame:
    H = pd.read_parquet(PROC / "holdings.parquet", columns=["fund", "period", "cusip", "shares"])
    H = H[H["period"].dt.is_quarter_end & (H["shares"] > 0)]
    H["q"] = BF.qn(H["period"])
    H = H[["fund", "cusip", "q"]].drop_duplicates()
    L = pd.read_parquet(PROC / "labels.parquet", columns=["fund", "period", "cusip", "kind"])
    L["q"] = BF.qn(L["period"])
    fq = L[["fund", "q", "period"]].drop_duplicates(["fund", "q"])  # usable (t-1, t) pairs
    U = pd.read_parquet(PROC / "universe.parquet", columns=["period", "cusip", "rank"])
    U["q"] = BF.qn(U["period"]) + 1  # membership at t-1 applies to t
    U = U.rename(columns={"rank": "size_rank"})[["cusip", "q", "size_rank"]]

    held_prev = H.assign(q=H["q"] + 1, hp=1)
    C = fq.merge(U, on="q")
    C = C.merge(held_prev, on=["fund", "cusip", "q"], how="left")
    C = C[C["hp"].isna()].drop(columns="hp")  # not held at t-1
    new = L[L["kind"] == "new position"][["fund", "cusip", "q"]].assign(y=1)
    C = C.merge(new, on=["fund", "cusip", "q"], how="left")
    C["y"] = C["y"].fillna(0).astype(int)

    # history: held at any earlier quarter, and quarters since the last one
    last = H.rename(columns={"q": "q_held"})
    Cm = C[["fund", "cusip", "q"]].merge(last, on=["fund", "cusip"], how="left")
    Cm = Cm[Cm["q_held"] < Cm["q"] - 1]
    lastq = Cm.groupby(["fund", "cusip", "q"])["q_held"].max().rename("lastq").reset_index()
    C = C.merge(lastq, on=["fund", "cusip", "q"], how="left")
    C["held_before"] = C["lastq"].notna().astype(int)
    C["since_exit"] = (C["q"] - C["lastq"]).fillna(99)

    # peers at t-1 (all sample funds; a fund's own row is a tiny share of 50-300 funds)
    nf = H.groupby("q")["fund"].nunique().rename("nf")
    ph = H.groupby(["cusip", "q"]).size().rename("nh").reset_index().merge(nf, on="q")
    ph["peer_hold"] = ph["nh"] / ph["nf"]
    C = C.merge(ph.assign(q=ph["q"] + 1)[["cusip", "q", "peer_hold"]], on=["cusip", "q"], how="left")
    pn = new.groupby(["cusip", "q"]).size().rename("nn").reset_index().merge(nf, on="q")
    pn["peer_new"] = pn["nn"] / pn["nf"]
    C = C.merge(pn.assign(q=pn["q"] + 1)[["cusip", "q", "peer_new"]], on=["cusip", "q"], how="left")
    C[["peer_hold", "peer_new"]] = C[["peer_hold", "peer_new"]].fillna(0)

    # fund at t-1
    fn = H.groupby(["fund", "q"]).size().rename("fund_n").reset_index()
    C = C.merge(fn.assign(q=fn["q"] + 1), on=["fund", "q"], how="left")
    rate = new.groupby(["fund", "q"]).size().rename("n_new").reset_index().merge(fn, on=["fund", "q"])
    rate["fund_new_rate"] = rate["n_new"] / rate["fund_n"]
    C = C.merge(rate.assign(q=rate["q"] + 1)[["fund", "q", "fund_new_rate"]], on=["fund", "q"], how="left")
    C["fund_new_rate"] = C["fund_new_rate"].fillna(0)

    R = BF.stock_returns()
    C = C.merge(R.assign(q=R["q"] + 1).rename(columns={"ret": "ret_lag1", "mom4": "mom4_lag1"}),
                on=["cusip", "q"], how="left")
    C["fund_id"] = C["fund"].astype("category").cat.codes
    return C


def per_group(te: pd.DataFrame, score: str) -> tuple[float, float]:
    aucs, hits = [], []
    for _, g in te.groupby(["fund", "q"]):
        k = int(g["y"].sum())
        if k == 0 or k == len(g):
            continue
        aucs.append(roc_auc_score(g["y"], g[score]))
        hits.append(g.nlargest(k, score)["y"].mean())
    return float(np.mean(aucs)), float(np.mean(hits))


def main():
    C = panel()
    tr, va = C[C["period"] <= TRAIN_END], C[(C["period"] > TRAIN_END) & (C["period"] <= VAL_END)]
    te = C[C["period"] > VAL_END].copy()
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
    dtr = lgb.Dataset(tr[FEATS], tr["y"], categorical_feature=["fund_id"])
    dva = lgb.Dataset(va[FEATS], va["y"], reference=dtr)
    m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    te["p"] = m.predict(te[FEATS], num_iteration=m.best_iteration)
    te["pop"] = te["peer_hold"] + 1e-6 * te["peer_new"]
    te["reentry"] = te["held_before"] * 100 - te["since_exit"].clip(upper=99) + 1e-6 * te["peer_hold"]
    gm = te.groupby(["fund", "q"])["y"].agg(["mean", "sum", "size"])
    gm = gm[(gm["sum"] > 0) & (gm["sum"] < gm["size"])]  # same fund-quarters as the scored models
    rows = [{"model": "base rate (random)", "auc": 0.5, "hit_at_k": gm["mean"].mean()}]
    for name, col in [("peer popularity", "pop"), ("re-enter past holdings", "reentry"), ("LightGBM", "p")]:
        a, h = per_group(te, col)
        rows.append({"model": name, "auc": a, "hit_at_k": h})
    rows.append({"model": "info", "candidates_test": len(te), "entries_test": int(te["y"].sum()),
                 "fund_quarters": te.groupby(["fund", "q"]).ngroups})
    imp = pd.Series(m.feature_importance("gain"), index=FEATS)
    rows.append({"model": "importance", **(imp / imp.sum()).round(3).to_dict()})

    # returns of surprising vs expected new positions, pre-disclosure window
    import rq3_v2 as R3
    W, cmap = R3.price_panel()
    Uq = pd.read_parquet(PROC / "universe.parquet", columns=["period", "cusip"])
    Hf = pd.read_parquet(PROC / "holdings.parquet", columns=["fund", "period", "filed"])
    Hf = Hf[Hf["period"].dt.is_quarter_end]
    first = Hf.groupby(["fund", "period"])["filed"].min().rename("first_filed").reset_index()
    E = te[te["y"] == 1].merge(first, on=["fund", "period"], how="left")
    E["end"] = np.minimum(pd.to_datetime(E["first_filed"]).fillna(E["period"] + pd.Timedelta(days=45)),
                          E["period"] + pd.Timedelta(days=45))
    E["ticker"] = E["cusip"].map(cmap)
    E["t3"] = E.groupby(["fund", "q"])["p"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if len(s) >= 3 else np.nan)
    spreads = []
    for q, g in E.groupby("q"):
        qend = g["period"].iloc[0]
        if qend + pd.Timedelta(days=45) > W.index.max():
            continue
        univ = Uq[Uq["period"] == qend]["cusip"].map(cmap).dropna().unique()
        g = g.copy()
        for end, gg in g.groupby("end"):
            r = R3.window_returns(W, qend, end)
            g.loc[gg.index, "ret"] = gg["ticker"].map(r) - r.reindex(univ).mean()
        spreads.append(g[g["t3"] == 0]["ret"].mean() - g[g["t3"] == 2]["ret"].mean())
    mu, t, p, n = R3.nw_mean(pd.Series(spreads))
    rows.append({"model": "returns: surprising minus expected new positions (pre-disclosure, %)",
                 "spread_pct": mu * 100, "t": t, "p": p, "quarters": n})
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "entry_model.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
