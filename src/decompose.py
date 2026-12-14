"""Per-fund decomposition of trade predictability (test period).

For each fund, accuracy is split into four parts that add up to 100%:
  habit      = accuracy of the fund's training-period majority action
  public     = LightGBM on public pre-disclosure features, minus habit
  direction  = LightGBM also given the fund's actual quarter-t buy share
               (unknowable in advance), minus LightGBM
  selection  = 100% minus that: positions still mispredicted when the
               fund's direction is known, i.e. which stocks it trades
Means across funds with fund-resampled 95% CIs, for each 13F sample.
Writes experiments/decompose.csv and experiments/decompose_per_fund.csv.

Usage: OMP_NUM_THREADS=2 .venv/bin/python src/decompose.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(0)
SAMPLES = [("hand-picked", "main"), ("Form ADV", "adv"), ("long-only", "longonly")]


def run(sample: str) -> pd.DataFrame:
    os.environ["SAMPLE"] = sample
    import importlib
    import sample as SMP
    importlib.reload(SMP)
    import baselines as BS
    import robustness as RB
    import rq1_extra as X
    for mod in (BS, RB, X):
        importlib.reload(mod)
    T = pd.read_parquet(SMP.PROC / "features.parquet")
    tr, va, te = RB.train_split(T)
    tr, va, te = tr.copy(), va.copy(), te.copy()
    y = te["y"].to_numpy()
    p0 = RB.majority_pred(tr, te)
    m, it = X.fit(tr, va, BS.FEATURES)
    p1 = m.predict(te[BS.FEATURES], num_iteration=it).argmax(1)
    for d in (tr, va, te):
        d["oracle_buy_share"] = X.split_half_shares(d.reset_index(drop=True))[0]  # other half only, no own label
    of = BS.FEATURES + ["oracle_buy_share"]
    m, it = X.fit(tr, va, of)
    p2 = m.predict(te[of], num_iteration=it).argmax(1)
    f = te["fund"].to_numpy()
    a = pd.DataFrame({"a0": p0 == y, "a1": p1 == y, "a2": p2 == y}).groupby(f).mean() * 100
    return pd.DataFrame({"habit": a["a0"], "public": a["a1"] - a["a0"], "direction": a["a2"] - a["a1"],
                         "selection": 100 - a["a2"]})


def main():
    per, rows = [], []
    for name, s in SAMPLES:
        D = run(s)
        per.append(D.assign(sample=name))
        for c in D.columns:
            bs = [D[c].iloc[rng.integers(0, len(D), len(D))].mean() for _ in range(2000)]
            rows.append({"sample": name, "part": c, "funds": len(D), "mean": D[c].mean(), "median": D[c].median(),
                         "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
        print(name, D.mean().round(1).to_dict(), flush=True)
    pd.concat(per).rename_axis("fund").reset_index().to_csv(ROOT / "experiments" / "decompose_per_fund.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "experiments" / "decompose.csv", index=False)
    print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
