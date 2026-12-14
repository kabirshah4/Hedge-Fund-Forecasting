"""Habit-direction-selection framework (pre-registered in STATUS.md 2026-12-14).

Part A: stronger habit baselines (training-period parameters; histories up to t-1):
  global majority, fund majority, fund-stock majority, smoothed fund-stock frequencies,
  first-order Markov (fund x last action), recency-weighted fund frequencies, logistic
  regression with fund and last-action effects.
Part B: nested LightGBM information sets and log-loss decomposition:
  L0 per-fund class frequencies -> L1 + fund-level info -> L2 + position history ->
  L3 + stock characteristics (= main model) -> L4 + split-half realized direction (diagnostic).
  Delta_k = L_{k-1} - L_k (order-dependent predictive contributions, not causal).
Metrics: mean per-fund accuracy gain over fund majority, log-loss, within-fund-quarter AUC
(buys vs sells, fund-quarters with both, >= 4 positions, averaged per fund then across funds).
CIs resample funds; differences also resample funds and quarters jointly.
Output: <EXP>/framework_baselines.csv, <EXP>/framework_nested.csv
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

import baselines as B
from rq1_extra import split_half_shares

FUND = ["fund_id", "fund_changed", "fund_buy_share", "fund_hist_mean_action", "n_holdings", "epu_lag1"]
HIST = ["act_lag1", "act_lag2", "act_lag3", "holding_age", "log_weight", "rank_in_fund"]
STOCK = [f for f in B.FEATURES if f not in FUND + HIST]
EPS = 1e-6

T = pd.read_parquet(B.PROC / "features.parquet")
L = pd.read_parquet(B.PROC / "labels.parquet", columns=["fund", "cusip", "period", "label"])
L["q"] = L["period"].dt.year * 4 + (L["period"].dt.month - 1) // 3
L["y"] = L["label"].map({"SELL": 0, "HOLD": 1, "BUY": 2})
qmap = T[["period"]].drop_duplicates().assign(q=lambda d: d.period.dt.year * 4 + (d.period.dt.month - 1) // 3)
T = T.merge(qmap.rename(columns={"q": "qq"}), on="period", how="left")

# fund-stock action counts from all quarters strictly before t
L = L.sort_values(["fund", "cusip", "q"])
for a in (0, 1, 2):
    L[f"c{a}"] = (L["y"] == a).astype(float)
    L[f"n{a}"] = L.groupby(["fund", "cusip"])[f"c{a}"].cumsum() - L[f"c{a}"]
T = T.merge(L[["fund", "cusip", "q", "n0", "n1", "n2"]].rename(columns={"q": "qq"}), on=["fund", "cusip", "qq"], how="left")
for a in (0, 1, 2):
    T[f"n{a}"] = T[f"n{a}"].fillna(0)

tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
te = T[T.period > B.VAL_END].copy()
y = te["y"].to_numpy(); f = te["fund"].to_numpy(); qte = te["qq"].to_numpy()
glob = tr.y.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).to_numpy()
ffreq = tr.groupby("fund")["y"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
PF = np.vstack([ffreq.loc[x].to_numpy() if x in ffreq.index else glob for x in f])
PF = (PF + 1e-3) / (PF + 1e-3).sum(1, keepdims=True)
fmaj = PF.argmax(1)


def norm(P):
    P = np.clip(P, EPS, None)
    return P / P.sum(1, keepdims=True)


# ---------- Part A: habit baselines ----------
probs = {}
probs["global majority"] = np.tile(glob, (len(te), 1))
probs["fund majority (paper baseline)"] = PF
N = te[["n0", "n1", "n2"]].to_numpy()
probs["fund-stock majority"] = np.where(N.sum(1, keepdims=True) > 0, (N == N.max(1, keepdims=True)) + 1e-3, PF)
alpha = 5.0
probs["smoothed fund-stock (alpha=5)"] = (N + alpha * PF) / (N.sum(1, keepdims=True) + alpha)
# Markov: P(a | fund, last action) on training, smoothed toward fund frequencies
trm = tr.assign(last=tr["act_lag1"].fillna(-1).astype(int))
cnt = trm.groupby(["fund", "last", "y"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
last_te = te["act_lag1"].fillna(-1).astype(int).to_numpy()
M = np.zeros((len(te), 3))
for i, (fu, la) in enumerate(zip(f, last_te)):
    c = cnt.loc[(fu, la)].to_numpy() if (fu, la) in cnt.index else np.zeros(3)
    M[i] = (c + alpha * PF[i]) / (c.sum() + alpha)
probs["Markov (fund x last action)"] = M
# recency-weighted fund frequencies over all past quarters (half-life 4 quarters), up to t-1
Lf = L.groupby(["fund", "q"])[["c0", "c1", "c2"]].sum().reset_index()
lam = 0.5 ** (1 / 4)
rw = {}
for fu, g in Lf.groupby("fund"):
    g = g.sort_values("q"); acc = np.zeros(3); prev = None; out = {}
    for q_, c in zip(g.q, g[["c0", "c1", "c2"]].to_numpy()):
        if prev is not None:
            acc = acc * lam ** (q_ - prev)
        out[q_ + 1] = acc.copy(); acc = acc + c; prev = q_
    rw[fu] = out
R = np.vstack([rw.get(fu, {}).get(q_, np.zeros(3)) for fu, q_ in zip(f, qte)])
probs["recency-weighted fund (half-life 4q)"] = (R + alpha * PF) / (R.sum(1, keepdims=True) + alpha)
# logistic regression with fund and last-action effects
enc = OneHotEncoder(handle_unknown="ignore")
Xtr = enc.fit_transform(trm[["fund"]].assign(last=trm["last"].astype(str)))
lr = LogisticRegression(max_iter=300, C=1.0).fit(Xtr, tr.y)
probs["logistic (fund + last action)"] = lr.predict_proba(enc.transform(te[["fund"]].assign(last=last_te.astype(str))))

# ---------- Part B: nested LightGBM information sets ----------
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
T["or_buy"], T["or_sell"] = split_half_shares(T)
T["half"] = np.random.default_rng(0).integers(0, 2, len(T))
tr = T[T.period <= B.TRAIN_END]; va = T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)]
te2 = T[T.period > B.VAL_END]
LAGS = ["act_lag1", "act_lag2", "act_lag3"]; WRA = [h for h in HIST if h not in LAGS]
nested = {"L1 + fund-level": FUND, "L2a + lagged actions": FUND + LAGS, "L2 + position history": FUND + HIST,
          "R2 + stock characteristics (reversed order)": FUND + STOCK,
          "P2 + weight, rank, age (position reversed)": FUND + WRA,
          "L3 + stock characteristics (main)": B.FEATURES, "L4 + realized direction (diagnostic)": B.FEATURES + ["or_buy", "or_sell"]}
for name, F in nested.items():
    m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                  valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    probs[name] = m.predict(te2[F], num_iteration=m.best_iteration)
    print(name, flush=True)

# ---------- metrics ----------
funds = np.unique(f); qs = np.unique(qte)
rng = np.random.default_rng(0)
fdraw = [rng.integers(0, len(funds), len(funds)) for _ in range(2000)]
r2 = np.random.default_rng(1)
twdraw = [(r2.integers(0, len(funds), len(funds)), r2.integers(0, len(qs), len(qs))) for _ in range(1000)]


def per_fund(v):
    return pd.Series(v).groupby(f).mean().reindex(funds).to_numpy()


def ci_f(v):
    return np.nanpercentile([np.nanmean(v[d]) for d in fdraw], [2.5, 97.5])


def ci_tw(v):  # v: per-row values; resample funds and quarters, row-weighted per fund, funds averaged
    D = pd.DataFrame({"f": f, "q": qte, "v": v})
    S = D.groupby(["f", "q"])["v"].agg(["sum", "count"])
    Sm = S["sum"].unstack().reindex(index=funds, columns=qs).fillna(0).to_numpy()
    Cn = S["count"].unstack().reindex(index=funds, columns=qs).fillna(0).to_numpy()
    out = []
    for fi, qi in twdraw:
        num_ = Sm[np.ix_(fi, qi)].sum(1); den = Cn[np.ix_(fi, qi)].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.nanmean(num_ / np.where(den > 0, den, np.nan)))
    return np.nanpercentile(out, [2.5, 97.5])


def within_auc(score, by_half=False):
    D = pd.DataFrame({"f": f, "q": qte, "y": y, "s": score, "h": te2["half"].to_numpy() if by_half else 0})
    D = D[D.y != 1]; D["b"] = (D.y == 2).astype(int)
    a = [(k[0], roc_auc_score(x.b, x.s)) for k, x in D.groupby(["f", "q", "h"]) if x.b.nunique() == 2 and len(x) >= 4]
    return pd.DataFrame(a, columns=["f", "auc"]).groupby("f")["auc"].mean().reindex(funds).to_numpy()


hit_b = (fmaj == y).astype(float)
ref = probs["L3 + stock characteristics (main)"]
ref_hit = (ref.argmax(1) == y).astype(float)
ref_ll = -np.log(norm(ref)[np.arange(len(y)), y])
rows = []
for name, Pm in probs.items():
    Pn = norm(np.asarray(Pm, float))
    hit = (Pn.argmax(1) == y).astype(float)
    ll = -np.log(Pn[np.arange(len(y)), y])
    gain = per_fund(hit - hit_b) * 100
    dacc = hit - ref_hit; dll = ll - ref_ll
    wa = within_auc(Pn[:, 2] - Pn[:, 0], by_half=name.startswith("L4"))
    dwa = wa - within_auc(norm(ref)[:, 2] - norm(ref)[:, 0], by_half=name.startswith("L4"))
    rows.append({"model": name, "fund_acc": np.nanmean(per_fund(hit)) * 100, "gain": np.nanmean(gain),
                 "gain_lo": ci_f(gain)[0], "gain_hi": ci_f(gain)[1], "logloss": ll.mean(),
                 "diff_vs_main": np.nanmean(per_fund(dacc)) * 100, "diff_lo2": ci_tw(dacc * 100)[0], "diff_hi2": ci_tw(dacc * 100)[1],
                 "within_auc": np.nanmean(wa), "auc_lo": ci_f(wa)[0], "auc_hi": ci_f(wa)[1],
                 "auc_diff_vs_main": np.nanmean(dwa), "auc_diff_lo": ci_f(dwa)[0], "auc_diff_hi": ci_f(dwa)[1]})
    print(rows[-1]["model"], round(rows[-1]["gain"], 2), round(rows[-1]["logloss"], 4), round(rows[-1]["within_auc"], 3), flush=True)
pd.DataFrame(rows).to_csv(B.EXP / "framework_baselines.csv", index=False)

# nested log-loss decomposition with CIs on each Delta (per-row loss differences)
seqs = {"main": ["fund majority (paper baseline)", "L1 + fund-level", "L2a + lagged actions", "L2 + position history",
                  "L3 + stock characteristics (main)", "L4 + realized direction (diagnostic)"],
        "reversed": ["fund majority (paper baseline)", "L1 + fund-level", "R2 + stock characteristics (reversed order)",
                     "L3 + stock characteristics (main)"],
        "position reversed": ["fund majority (paper baseline)", "L1 + fund-level", "P2 + weight, rank, age (position reversed)",
                              "L2 + position history"]}
nrows = []
for order, seq in seqs.items():
  LL = {k: -np.log(norm(np.asarray(probs[k], float))[np.arange(len(y)), y]) for k in seq}
  for a_, b_ in zip(seq[:-1], seq[1:]):
    d = LL[a_] - LL[b_]
    pf_ = per_fund(d)
    nrows.append({"order": order, "step": b_, "delta_logloss": d.mean(), "delta_pct_of_L0": 100 * d.mean() / LL[seq[0]].mean(),
                  "fund_lo": ci_f(pf_)[0], "fund_hi": ci_f(pf_)[1], "tw_lo": ci_tw(d)[0], "tw_hi": ci_tw(d)[1]})
pd.DataFrame(nrows).to_csv(B.EXP / "framework_nested.csv", index=False)
print(pd.DataFrame(nrows).round(4).to_string(index=False))
pm = norm(ref).argmax(1); err = pm != y
eb = {"errors_share": err.mean(), "buy_sell_swaps": ((pm != 1) & (y != 1) & err).sum() / err.sum(),
      "involving_hold": ((pm == 1) | (y == 1))[err].mean()}
pd.DataFrame([eb]).to_csv(B.EXP / "framework_errors.csv", index=False); print(eb)
