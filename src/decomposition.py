"""Formal habit-vs-selection decomposition (reviewer request). Four LightGBM configurations, same
settings and split as baselines.py:
  habit-only      fund-level information (fund id, last-quarter fund activity, fund history, size, EPU)
  selection-only  position-level information (own past actions, age, weight, rank, returns, size, peers)
  combined        both (the main model)
  oracle          both + the fund's realized quarter-t buy and sell shares (diagnostic, not a bound)
Metrics: mean per-fund accuracy and gain over the per-fund majority action; paired difference vs combined;
log-loss skill vs per-fund training class frequencies; within-fund-quarter BUY-vs-SELL AUC.
CIs resample funds (2000 draws). Output: <EXP>/decomposition.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import baselines as B

def split_half_shares(d, seed=0):
    """Fund-quarter buy/sell shares from the OTHER random half of the fund-quarter's positions
    (excludes the row's own label and is constant within each half, so no row-level leak)."""
    import numpy as _np
    h = _np.random.default_rng(seed).integers(0, 2, len(d))
    k = d[["fund", "q"]].copy(); k["h"] = h; k["b"] = (d["y"] == 2).to_numpy(); k["s"] = (d["y"] == 0).to_numpy()
    agg = k.groupby(["fund", "q", "h"])[["b", "s"]].mean().reset_index()
    agg["h"] = 1 - agg["h"]  # attach each half's shares to the other half
    m = k.merge(agg, on=["fund", "q", "h"], how="left", suffixes=("", "_o"))
    return m["b_o"].to_numpy(), m["s_o"].to_numpy()

FUND = ["fund_id", "fund_changed", "fund_buy_share", "fund_hist_mean_action", "n_holdings", "epu_lag1"]
POS = [f for f in B.FEATURES if f not in FUND]
T = pd.read_parquet(B.PROC / "features.parquet")
g = T.groupby(["fund", "q"])["y"]
T["fq_buy_full"] = g.transform(lambda s: (s == 2).mean())
T["or_buy"], T["or_sell"] = split_half_shares(T)
# simple fund-stock propensity: share of BUY among the fund's past actions on this stock
lag = T[["act_lag1", "act_lag2", "act_lag3"]]
T["prop_rule"] = ((lag == 2).sum(1) - (lag == 0).sum(1)) / lag.notna().sum(1).replace(0, np.nan)
FQ = T.groupby(["fund", "q"]).agg(period=("period", "first"), y_buy=("fq_buy_full", "first"), **{c: (c, "first") for c in FUND}).reset_index()
from sklearn.model_selection import KFold
PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1, seed=7)
trq = FQ[FQ.period <= B.TRAIN_END]; FQ["pred_buy"] = np.nan
for a_, b_ in KFold(5, shuffle=True, random_state=0).split(trq):
    mm = lgb.train(PR, lgb.Dataset(trq.iloc[a_][FUND], trq.iloc[a_].y_buy, categorical_feature=["fund_id"]), 300)
    FQ.loc[trq.index[b_], "pred_buy"] = mm.predict(trq.iloc[b_][FUND])
mm = lgb.train(PR, lgb.Dataset(trq[FUND], trq.y_buy, categorical_feature=["fund_id"]), 300)
rest = FQ.period > B.TRAIN_END; FQ.loc[rest, "pred_buy"] = mm.predict(FQ.loc[rest, FUND])
T = T.merge(FQ[["fund", "q", "pred_buy"]], on=["fund", "q"], how="left")
tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END].copy()
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
y, f = te.y.to_numpy(), te.fund.to_numpy()
maj = tr.groupby("fund")["y"].agg(lambda s: s.value_counts().idxmax())
pm = te.fund.map(maj).fillna(int(tr.y.value_counts().idxmax())).to_numpy()
freq = tr.groupby("fund")["y"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
glob = tr.y.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0)
pb = te.fund.map(lambda x: None).to_frame()  # placeholder
base_p = np.vstack([freq.loc[x].to_numpy() if x in freq.index else glob.to_numpy() for x in f])
base_p = (base_p + 1e-3) / (base_p + 1e-3).sum(1, keepdims=True)
def ll(p): return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()
ll_base = ll(base_p)
funds = np.unique(f); rng = np.random.default_rng(0); draws = [rng.integers(0, len(funds), len(funds)) for _ in range(2000)]
def boot(per_fund):  # per_fund: Series indexed by fund
    v = per_fund.reindex(funds).to_numpy(); return np.nanpercentile([np.nanmean(v[d]) for d in draws], [2.5, 97.5])
def within_auc(score):
    D = pd.DataFrame({"f": f, "q": te.q.to_numpy(), "y": y, "s": score}); D = D[D.y != 1]; D["b"] = (D.y == 2).astype(int)
    a = [(k[0], roc_auc_score(x.b, x.s)) for k, x in D.groupby(["f", "q"]) if x.b.nunique() == 2 and len(x) >= 4]
    return pd.DataFrame(a, columns=["f", "auc"]).groupby("f")["auc"].mean()
HIST = ["act_lag1", "act_lag2", "act_lag3", "holding_age", "log_weight", "rank_in_fund"]
STOCK = [x for x in POS if x not in HIST]
cfg = {"habit-only": FUND, "position history": HIST, "stock characteristics": STOCK, "selection-only": POS,
       "combined": B.FEATURES, "two-stage": B.FEATURES + ["pred_buy"],
       "oracle buy share": B.FEATURES + ["or_buy"], "oracle": B.FEATURES + ["or_buy", "or_sell"]}
res, acc_f, hits = [], {}, {}
for name, F in cfg.items():
    cat = ["fund_id"] if "fund_id" in F else []
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=cat)], callbacks=[lgb.early_stopping(100, verbose=False)])
    pr = m.predict(te[F], num_iteration=m.best_iteration)
    hit = pd.Series(pr.argmax(1) == y).groupby(f).mean(); hb = pd.Series(pm == y).groupby(f).mean()
    acc_f[name] = hit; hits[name] = (pr.argmax(1) == y).astype(float); gain = (hit - hb) * 100
    wa = within_auc(pr[:, 2] - pr[:, 0])
    row = {"config": name, "fund_acc": hit.mean() * 100, "gain": gain.mean(), "gain_lo": boot(gain)[0], "gain_hi": boot(gain)[1],
           "ll_skill_pct": 100 * (1 - ll(pr) / ll_base), "within_auc": wa.mean(), "auc_lo": boot(wa)[0], "auc_hi": boot(wa)[1]}
    res.append(row); print(row, flush=True)
qs = np.unique(te.q.to_numpy()); fqhit = {}
for name in cfg:
    pass
wa = within_auc(te["prop_rule"].fillna(0).to_numpy())
res.append({"config": "propensity rule (AUC only)", "within_auc": wa.mean(), "auc_lo": boot(wa)[0], "auc_hi": boot(wa)[1]})
acc_f["propensity rule (AUC only)"] = acc_f["combined"]; hits["propensity rule (AUC only)"] = hits["combined"]
for r in res:
    d = (acc_f[r["config"]] - acc_f["combined"]) * 100
    r["diff_vs_comb"], r["diff_lo"], r["diff_hi"] = d.mean(), *boot(d)
    # two-way: resample funds and test quarters jointly
    D = pd.DataFrame({"f": f, "q": te.q.to_numpy(), "d": (hits[r["config"]] - hits["combined"]).astype(float)})
    cell = D.groupby(["f", "q"])["d"].mean().unstack()
    r2 = np.random.default_rng(1); vals = []
    for _ in range(1000):
        fi = r2.integers(0, cell.shape[0], cell.shape[0]); qi = r2.integers(0, cell.shape[1], cell.shape[1])
        sub = cell.iloc[fi, qi]; vals.append(np.nanmean(sub.mean(axis=1)) * 100)
    r["diff_lo2"], r["diff_hi2"] = np.nanpercentile(vals, [2.5, 97.5])
R = pd.DataFrame(res); R.to_csv(B.EXP / "decomposition.csv", index=False); print(R.round(3).to_string(index=False))
