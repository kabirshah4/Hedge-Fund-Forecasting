"""Does the result depend on 2021 being the validation year? (fourth review)

The test period (2022Q1 on) is fixed. Only how LightGBM picks its number of
boosting rounds changes:
  main            train <= 2020, early stopping on 2021 (as in the paper)
  val 2020        train <= 2019, early stopping on 2020
  val 2019-2020   train <= 2018, early stopping on 2019-2020
  fixed rounds    train <= 2021 (validation year folded in), no early
                  stopping: 100 / 300 / 1000 rounds
Gain = mean over funds of (LightGBM - majority) accuracy, percentage points;
the majority class comes from the same training rows. 95% CI: fund bootstrap.

Output: experiments*/val_sensitivity.csv
Usage:  [SAMPLE=adv] .venv/bin/python src/val_sensitivity.py
"""

import numpy as np
import pandas as pd

import baselines as BS
import robustness as RB
import sample as SMP

rng = np.random.default_rng(5)


def gain(train, val, test, rounds=None):
    feats = BS.FEATURES
    if rounds is None:
        m, it = RB.fit(train, val, feats, RB.PARAMS)
    else:
        m, it = RB.fit(train, None, feats, RB.PARAMS, rounds=rounds)
    p = m.predict(test[feats], num_iteration=it).argmax(1)
    maj = RB.majority_pred(train, test)
    y = test["y"].to_numpy()
    d = pd.DataFrame({"f": test["fund"].to_numpy(), "d": (p == y).astype(float) - (maj == y)}).groupby("f")["d"].mean().to_numpy()
    draws = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return d.mean() * 100, *(np.percentile(draws, [2.5, 97.5]) * 100), it


def main() -> None:
    T = pd.read_parquet(SMP.PROC / "features.parquet")
    test = T[T["period"] > BS.VAL_END]
    P = T["period"]
    Y = lambda y: pd.Timestamp(f"{y}-12-31")  # noqa: E731
    rows = []
    specs = [("main (validate on 2021)", P <= Y(2020), (P > Y(2020)) & (P <= Y(2021)), None),
             ("validate on 2020", P <= Y(2019), (P > Y(2019)) & (P <= Y(2020)), None),
             ("validate on 2019-2020", P <= Y(2018), (P > Y(2018)) & (P <= Y(2020)), None)]
    specs += [(f"no validation, {r} rounds", P <= Y(2021), None, r) for r in (100, 300, 1000)]
    for name, tr, va, rounds in specs:
        g, lo, hi, it = gain(T[tr], None if va is None else T[va], test, rounds)
        rows.append({"variant": name, "gain_points": g, "ci_low": lo, "ci_high": hi, "rounds": it})
        print(rows[-1], flush=True)
    out = SMP.EXP
    pd.DataFrame(rows).to_csv(out / "val_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
