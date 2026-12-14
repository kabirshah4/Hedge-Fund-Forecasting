"""Synthetic validation of the nested log-loss decomposition (pre-registered 2026-12-14).
Labels are replaced by planted mechanisms on the real features of the hand-picked sample (BUY/SELL only,
HOLD kept as is). Each mechanism should be picked up by the matching step of the decomposition:
  null            : y ~ Bernoulli(fund's training buy share)               -> no step
  manager habit   : y ~ Bernoulli(fund-specific constant)                   -> L1 (fund-level)
  position habit  : y repeats the fund's last action on the stock w.p. 0.8 -> L2 (position history)
  direction shock : fund-quarter direction d ~ Bernoulli(.5); y = d w.p. .8 -> L4 (realized direction)
  stock selection : y = BUY if momentum and size rank both above median, w.p. .8 -> L3 (stock characteristics)
  mixed           : position habit on half the funds, stock selection on the rest -> L2 and L3
Three draws each; report Delta log-loss per step (share of L0). Output: experiments/synthetic_framework.csv"""
import lightgbm as lgb
import numpy as np
import pandas as pd

import baselines as B
from rq1_extra import split_half_shares

FUND = ["fund_id", "fund_changed", "fund_buy_share", "fund_hist_mean_action", "n_holdings", "epu_lag1"]
HIST = ["act_lag1", "act_lag2", "act_lag3", "holding_age", "log_weight", "rank_in_fund"]
STOCK = [f for f in B.FEATURES if f not in FUND + HIST]
P = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
T0 = pd.read_parquet(B.PROC / "features.parquet").reset_index(drop=True)
bs = T0.y != 1  # only BUY/SELL rows are relabelled


def plant(kind, rng):
    T = T0.copy(); n = len(T); y = T.y.to_numpy().copy()
    fu = T.fund.to_numpy(); funds = np.unique(fu)
    p_f = dict(zip(funds, rng.uniform(0.2, 0.8, len(funds))))
    if kind == "null":
        tb = T0[T0.period <= B.TRAIN_END].groupby("fund")["y"].apply(lambda s: (s == 2).mean())
        p = T.fund.map(tb).fillna(0.5).to_numpy()
        new = np.where(rng.random(n) < p, 2, 0)
    elif kind == "manager habit":
        p = np.array([0.15 if p_f[x] < 0.5 else 0.85 for x in fu])
        new = np.where(rng.random(n) < p, 2, 0)
    elif kind == "position habit":
        last = T.act_lag1.fillna(-1).to_numpy()
        base = np.where(rng.random(n) < 0.5, 2, 0)
        rep = (last != -1) & (last != 1) & (rng.random(n) < 0.8)
        new = np.where(rep, last, base)
    elif kind == "direction shock":
        key = pd.Series(list(zip(fu, T.q))); dq = {k: rng.integers(0, 2) * 2 for k in key.unique()}
        d = key.map(dq).to_numpy()
        new = np.where(rng.random(n) < 0.8, d, 2 - d)
    elif kind == "stock selection":
        hi = (T.mom4_lag1 > T.mom4_lag1.median()) & (T.size_rank < T.size_rank.median())
        tgt = np.where(hi, 2, 0)
        new = np.where(rng.random(n) < 0.8, tgt, 2 - tgt)
    elif kind == "mixed":
        half = set(rng.choice(funds, len(funds) // 2, replace=False))
        last = T.act_lag1.fillna(-1).to_numpy()
        rep = (last != -1) & (last != 1) & (rng.random(n) < 0.8)
        ph = np.where(rep, last, np.where(rng.random(n) < 0.5, 2, 0))
        hi = (T.mom4_lag1 > T.mom4_lag1.median()) & (T.size_rank < T.size_rank.median())
        ss = np.where(rng.random(n) < 0.8, np.where(hi, 2, 0), 2 - np.where(hi, 2, 0))
        new = np.where(np.isin(fu, list(half)), ph, ss)
    y[bs.to_numpy()] = new[bs.to_numpy()]
    T["y"] = y
    T["or_buy"], T["or_sell"] = split_half_shares(T)
    return T


def decompose(T):
    tr, va, te = T[T.period <= B.TRAIN_END], T[(T.period > B.TRAIN_END) & (T.period <= B.VAL_END)], T[T.period > B.VAL_END]
    yt = te.y.to_numpy()
    fr = tr.groupby("fund")["y"].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    g = tr.y.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).to_numpy()
    P0 = np.vstack([fr.loc[x].to_numpy() if x in fr.index else g for x in te.fund]) + 1e-3
    P0 /= P0.sum(1, keepdims=True)
    ll = [-np.log(P0[np.arange(len(yt)), yt]).mean()]
    for F in [FUND, FUND + HIST, B.FEATURES, B.FEATURES + ["or_buy", "or_sell"]]:
        m = lgb.train(P, lgb.Dataset(tr[F], tr.y, categorical_feature=["fund_id"]), 2000,
                      valid_sets=[lgb.Dataset(va[F], va.y, categorical_feature=["fund_id"])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        pr = np.clip(m.predict(te[F], num_iteration=m.best_iteration), 1e-6, 1)
        ll.append(-np.log(pr[np.arange(len(yt)), yt]).mean())
    return [100 * (ll[k] - ll[k + 1]) / ll[0] for k in range(4)]


rows = []
for kind in ["null", "manager habit", "position habit", "direction shock", "stock selection", "mixed"]:
    for draw in range(3):
        d = decompose(plant(kind, np.random.default_rng(100 + draw)))
        rows.append({"mechanism": kind, "draw": draw, "fund_level": d[0], "position_history": d[1],
                     "stock_chars": d[2], "realized_direction": d[3]})
        print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(B.EXP / "synthetic_framework.csv", index=False)
print(R.groupby("mechanism")[["fund_level", "position_history", "stock_chars", "realized_direction"]].mean().round(2))
