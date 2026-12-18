"""Pre-specified (STATUS.md R9, E7): the paper's core tests on Brazilian equity and hedge funds.
Same LightGBM settings and ladder as src/ladder.py: G(ID) fund only; G(H) + last three own actions; G(M) + mechanics
(fund-wide buy share and change share at t-1, drift, weight deviation, rank in fund); G(X) + stock features (last
quarter's return, universe rank, peer buy share among sample funds at t-1, log position value).
Split: train <= 2020Q4, validation 2021, test 2022Q1-2026Q1; test halves split at 2024-03-31.
Reports: gain over the fund majority per rung (fund and manager-cluster bootstrap), share of the full gain recovered by
past actions and by mechanics, within-fund-quarter AUC, persistence with the shared baseline and with disjoint
pre-test baselines (last 8 training quarters split 4/4), and the gain by |implied flow| tercile.
Writes experiments/brazil.csv."""
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent.parent
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
RUNGS = {"ID": ["fund_id"], "H": ["fund_id", "last", "act_lag2", "act_lag3"]}
RUNGS["M"] = RUNGS["H"] + ["fund_buy_share", "fund_changed", "drift", "wdev", "rel_rank"]
RUNGS["X"] = RUNGS["M"] + ["stock_ret", "univ_rank", "peer_buy", "log_value"]
TR, VA, HALF = pd.Timestamp("2020-12-31"), pd.Timestamp("2021-12-31"), pd.Timestamp("2024-03-31")
rng = np.random.default_rng(7)


def features(d):
    L = pd.read_parquet(d / "labels.parquet"); H = pd.read_parquet(d / "holdings.parquet")
    px = pd.read_parquet(d / "prices.parquet"); U = pd.read_parquet(d / "universe.parquet")
    L = L.sort_values(["fund", "cusip", "period"])
    g = L.groupby(["fund", "cusip"])
    for k in (1, 2, 3):  # own past actions on this position, only if consecutive transitions
        lag = g.y.shift(k); lp = g.period.shift(k)
        L[f"act_lag{k}"] = np.where(lp == L.prev - pd.offsets.QuarterEnd(k - 1), lag, np.nan)
    L["last"] = L.act_lag1.fillna(-1)
    fq = L.groupby(["fund", "period"]).y.agg(fund_buy_share=lambda s: (s == 2).mean(), fund_changed=lambda s: (s != 1).mean()).reset_index()
    fq["period"] = fq.period + pd.offsets.QuarterEnd(1)
    L = L.merge(fq, on=["fund", "period"], how="left")
    px = px.sort_values(["CD_ATIVO", "period"]); px["ret"] = px.groupby("CD_ATIVO").px.pct_change()
    px.loc[px.groupby("CD_ATIVO").period.diff().dt.days > 100, "ret"] = np.nan
    L = L.merge(px[["CD_ATIVO", "period", "ret"]].rename(columns={"CD_ATIVO": "cusip", "period": "prev", "ret": "stock_ret"}), on=["cusip", "prev"], how="left")
    L["w"] = L.value / L.groupby(["fund", "prev"]).value.transform("sum")
    L["book_ret"] = (L.w * L.stock_ret.fillna(0)).groupby([L.fund, L.prev]).transform("sum")
    L["drift"] = L.stock_ret - L.book_ret
    L["wdev"] = np.log(L.w) - np.log(L.w).groupby([L.fund, L.prev]).transform("mean")
    L["rel_rank"] = L.groupby(["fund", "prev"]).value.rank(ascending=False) / L.groupby(["fund", "prev"]).value.transform("size")
    L = L.merge(U[["period", "CD_ATIVO", "rank"]].rename(columns={"period": "prev", "CD_ATIVO": "cusip", "rank": "univ_rank"}), on=["prev", "cusip"], how="left")
    pb = L.groupby(["cusip", "period"]).y.agg(["sum", "size", lambda s: (s == 2).sum()]).reset_index(); pb.columns = ["cusip", "period", "s", "n", "b"]
    pb["period"] = pb.period + pd.offsets.QuarterEnd(1)
    L = L.merge(pb[["cusip", "period", "b", "n"]], on=["cusip", "period"], how="left")
    L["peer_buy"] = L.b / L.n; L["log_value"] = np.log(L.value)
    L["fund_id"] = pd.factorize(L.fund)[0]
    # implied flow of the fund over quarter t (contemporaneous; diagnostic only)
    Hv = H.groupby(["fund", "period"]).value.sum().rename("V").reset_index()
    hp = H.merge(px[["CD_ATIVO", "period", "px"]].rename(columns={"CD_ATIVO": "cusip"}).assign(period=lambda x: x.period - pd.offsets.QuarterEnd(1)),
                 on=["cusip", "period"], how="left")  # price at t for positions held at t-1
    pas = hp.assign(pv=hp.shares * hp.px).groupby(["fund", "period"]).pv.sum().rename("Vp").reset_index()
    pas["period"] = pas.period + pd.offsets.QuarterEnd(1)
    F = Hv.merge(pas, on=["fund", "period"]).merge(Hv.rename(columns={"V": "V0"}).assign(period=lambda x: x.period + pd.offsets.QuarterEnd(1)), on=["fund", "period"])
    F["flow"] = ((F.V - F.Vp) / F.V0).clip(-1, 1)
    return L.merge(F[["fund", "period", "flow"]], on=["fund", "period"], how="left")


def fit(tr, va, te, F):
    cat = ["fund_id"]
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=cat), 2000, valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(te[F], num_iteration=m.best_iteration)


def cboot(v, cl, n=2000):
    g = pd.DataFrame({"v": v, "c": cl}).groupby("c").v.agg(["sum", "count"]); s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    return np.percentile([(lambda i: s[i].sum() / c[i].sum())(rng.integers(0, len(g), len(g))) for _ in range(n)], [2.5, 97.5])


rows = []
for pop in ["equity", "hedge"]:
    d = ROOT / "data" / f"processed_brazil_{pop}"; L = features(d)
    tr, va, te = L[L.period <= TR], L[(L.period > TR) & (L.period <= VA)], L[L.period > VA].copy()
    maj = tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
    te = te[te.fund.isin(maj.index)].copy(); te["c_maj"] = (te.fund.map(maj) == te.y).astype(float)
    y = te.y.to_numpy()
    for k, F in RUNGS.items():
        p = fit(tr, va, te, F); te[f"c_{k}"] = (p.argmax(1) == y).astype(float); te[f"s_{k}"] = p[:, 2] - p[:, 0]
    fg = te.groupby("fund")[[c for c in te.columns if c.startswith("c_")]].mean() * 100
    cik = te.drop_duplicates("fund").set_index("fund").cik.reindex(fg.index)
    R = {"population": f"Brazil {pop}", "funds": len(fg), "managers": cik.nunique(), "rows": len(te), "acc_majority": fg.c_maj.mean()}
    for k in RUNGS:
        g = fg[f"c_{k}"] - fg.c_maj; R[f"gain_{k}"] = g.mean()
        R[f"gain_{k}_lo"], R[f"gain_{k}_hi"] = cboot(g.values, np.arange(len(g)))
        R[f"gain_{k}_mlo"], R[f"gain_{k}_mhi"] = cboot(g.values, cik.values)
    R["share_H"] = R["gain_H"] / R["gain_X"] if R["gain_X"] > 0 else np.nan
    R["share_M"] = R["gain_M"] / R["gain_X"] if R["gain_X"] > 0 else np.nan
    E = te[te.y != 1].assign(b=lambda x: (x.y == 2).astype(int))
    a = [roc_auc_score(x.b, x.s_X) for _, x in E.groupby(["fund", "period"]) if x.b.nunique() == 2 and len(x) >= 4]
    R["within_auc"] = np.mean(a) if a else np.nan
    # persistence
    q = sorted(tr.period.unique()); w1, w2 = q[-8:-4], q[-4:]
    wm = lambda qs: tr[tr.period.isin(qs)].groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
    m1, m2 = wm(w1), wm(w2); h1, h2 = te[te.period <= HALF], te[te.period > HALF]
    acc = lambda d: d.groupby("fund").c_X.mean(); base = lambda d, m: (d.fund.map(m) == d.y).groupby(d.fund).mean()
    S = pd.DataFrame({"s1": acc(h1) - h1.groupby("fund").c_maj.mean(), "s2": acc(h2) - h2.groupby("fund").c_maj.mean(),
                      "d1": acc(h1) - base(h1, m1), "d2": acc(h2) - base(h2, m2)}).dropna()
    for key, nm in [("s", "prs_shared"), ("d", "prs_disjoint")]:
        R[nm] = spearmanr(S[key + "1"], S[key + "2"]).statistic
        bs = [S.iloc[rng.integers(0, len(S), len(S))] for _ in range(2000)]
        v = [spearmanr(b[key + "1"], b[key + "2"]).statistic for b in bs]; R[nm + "_lo"], R[nm + "_hi"] = np.nanpercentile(v, [2.5, 97.5])
    R["prs_funds"] = len(S)
    # flow regimes
    fq = te.drop_duplicates(["fund", "period"])[["fund", "period", "flow"]].dropna()
    fq["t"] = pd.qcut(fq.flow.abs().rank(method="first"), 3, labels=["low", "mid", "high"])
    tt = te.merge(fq[["fund", "period", "t"]], on=["fund", "period"])
    for t in ["low", "high"]:
        D = tt[tt.t == t]; v = (D.c_X - D.c_maj) * 100; R[f"gain_flow_{t}"] = v.mean(); R[f"gain_flow_{t}_lo"], R[f"gain_flow_{t}_hi"] = cboot(v.values, D.fund.values)
    rows.append(R); print(pd.Series(R).to_string(), flush=True)
pd.DataFrame(rows).to_csv(ROOT / "experiments" / "brazil.csv", index=False)
