"""Fund-specific planted rules (review: the shared-rule controls favour a pooled model).

Table 2 plants the same rule in every planted fund, so a pooled LightGBM can
learn one shared split. Here each planted fund follows the momentum rule with
its OWN random sign: half the planted funds BUY when four-quarter momentum is
above the median (else SELL), the other half do the opposite. Pooled over
funds the rule cancels out, so the model must condition on fund identity.
Same design otherwise as hard_injection.py: a random 25% of funds, rule on
20% or 100% of their positions, 3 draws; attainable gain = per-fund better of
the rule's Bayes prediction and the majority baseline.

Output: experiments/hetero_injection.csv
Usage:  OMP_NUM_THREADS=2 .venv/bin/python src/hetero_injection.py
"""

import numpy as np
import pandas as pd

import learning_curves as LC
import robustness as RB

ROOT = LC.ROOT


def main():
    T0 = pd.read_parquet(ROOT / "data/processed/features.parquet").reset_index(drop=True)
    funds = T0["fund"].unique()
    mom = T0["mom4_lag1"].fillna(0).to_numpy()
    up = mom > np.median(mom)
    rows = []
    for strength in [0.2, 1.0]:
        for rep in range(3):
            r = np.random.default_rng(700 + rep)
            inj = list(r.choice(funds, int(round(0.25 * len(funds))), replace=False))
            sign = {f: (i % 2 == 0) for i, f in enumerate(r.permutation(inj))}  # balanced signs
            fsign = T0["fund"].map(sign)
            planted = fsign.notna().to_numpy()
            pos = fsign.fillna(False).astype(bool).to_numpy()
            rule = np.where(up == pos, 2, 0)  # BUY=2, SELL=0
            T = T0.copy()
            follow = planted & (r.random(len(T)) < strength)
            T.loc[follow, "y"] = rule[follow]
            tr, va, te = RB.train_split(T)
            pm = LC.fit_predict(tr, va, te)
            maj = RB.majority_pred(tr, te)
            y = te["y"].to_numpy()
            d = pd.DataFrame({"f": te["fund"].to_numpy(), "m": pm == y, "b": maj == y,
                              "r": rule[te.index] == y}).groupby("f").mean()
            di, do = d[d.index.isin(inj)], d[~d.index.isin(inj)]
            att = (np.maximum(di["r"], di["b"]) - di["b"]).mean() * 100
            gain = (di["m"] - di["b"]).mean() * 100
            rows.append({"rule": "momentum, fund-specific sign", "strength": strength, "rep": rep,
                         "attainable_gain": att, "model_gain": gain,
                         "recovered_pct": 100 * gain / att if att > 0 else np.nan,
                         "model_gain_other_funds": (do["m"] - do["b"]).mean() * 100})
            print(rows[-1], flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(ROOT / "experiments" / "hetero_injection.csv", index=False)
    print(G.groupby("strength")[["attainable_gain", "model_gain", "recovered_pct"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
