"""Step 30: harder planted signals (third review: are the positive controls too easy?).

The earlier controls plant a one-feature rule (BUY if four-quarter momentum is
positive). Here the planted rules are harder to learn, in three ways:

  interaction  BUY if momentum and size rank point the same way (both above
               or both below their medians), else SELL: an XOR of two visible
               features, so neither feature alone carries any signal.
  noisy        BUY with probability sigmoid(k * z), z = standardized momentum,
               k in {0.5, 1, 2}: a probabilistic rule, where even the best
               possible prediction is often wrong.
  hidden       the rule uses the stock's return two quarters back, which is NOT
               a model feature (the model sees only last-quarter return and
               four-quarter momentum, which partly reflect it).

Each rule is applied to a random 25% of funds, for 20% or 100% of their
positions (real labels otherwise); 3 draws each. For the planted funds we
report the attainable gain (the better of the rule's Bayes prediction and the
baseline, per fund), the model's gain, and the share recovered, i.e. a
sensitivity curve rather than a single easy test.

Output: experiments/hard_injection.csv
Usage:  .venv/bin/python src/hard_injection.py
"""

import numpy as np
import pandas as pd

import build_features as BF
import learning_curves as LC
import robustness as RB

ROOT = LC.ROOT


def ret_lag2(T: pd.DataFrame) -> np.ndarray:
    """Stock return in quarter t-2 (known before t; not a model feature)."""
    R = BF.stock_returns()[["cusip", "q", "ret"]].copy()
    R["q"] = R["q"] + 2
    m = T[["cusip", "q"]].merge(R, on=["cusip", "q"], how="left")
    return m["ret"].to_numpy()


def main():
    T0 = pd.read_parquet(ROOT / "data/processed/features.parquet").reset_index(drop=True)
    funds = T0["fund"].unique()
    mom = T0["mom4_lag1"].fillna(0).to_numpy()
    z = (mom - np.median(mom)) / (np.std(mom) + 1e-12)
    size = T0["size_rank"].fillna(T0["size_rank"].median()).to_numpy()
    r2 = np.nan_to_num(ret_lag2(T0))
    xor = np.where((mom > np.median(mom)) == (size > np.median(size)), 2, 0)
    rules = {"interaction": (lambda r: xor, lambda: xor)}
    for k in [0.5, 1.0, 2.0]:
        p = 1 / (1 + np.exp(-k * z))
        rules[f"noisy k={k}"] = ((lambda r, p=p: np.where(r.random(len(p)) < p, 2, 0)),
                                 (lambda p=p: np.where(p > 0.5, 2, 0)))  # Bayes prediction
    hid = np.where(r2 > 0, 2, 0)
    rules["hidden"] = (lambda r: hid, lambda: hid)

    rows = []
    for name, (draw, bayes) in rules.items():
        for strength in [0.2, 1.0]:
            for rep in range(3):
                r = np.random.default_rng(500 + rep)
                inj = set(r.choice(funds, int(round(0.25 * len(funds))), replace=False))
                T = T0.copy()
                lab = draw(r)
                follow = T["fund"].isin(inj).to_numpy() & (r.random(len(T)) < strength)
                T.loc[follow, "y"] = lab[follow]
                tr, va, te = RB.train_split(T)
                pm = LC.fit_predict(tr, va, te)
                maj = RB.majority_pred(tr, te)
                y = te["y"].to_numpy()
                b = bayes()[te.index]
                # Bayes-optimal on followed rows; on unfollowed rows the real label is the best guess
                # the rule cannot give, so the attainable predictor is the per-fund better of rule and baseline.
                d = pd.DataFrame({"f": te["fund"].to_numpy(), "m": pm == y, "b": maj == y,
                                  "r": b == y}).groupby("f").mean()
                di, do = d[d.index.isin(inj)], d[~d.index.isin(inj)]
                best = np.maximum(di["r"], di["b"])
                att = (best - di["b"]).mean() * 100
                gain = (di["m"] - di["b"]).mean() * 100
                rows.append({"rule": name, "strength": strength, "rep": rep, "attainable_gain": att,
                             "model_gain": gain, "recovered_pct": 100 * gain / att if att > 0 else np.nan,
                             "model_gain_other_funds": (do["m"] - do["b"]).mean() * 100})
                print(rows[-1], flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "experiments" / "hard_injection.csv", index=False)
    print(G.groupby(["rule", "strength"])[["attainable_gain", "model_gain", "recovered_pct"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
