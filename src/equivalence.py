"""Step 31: equivalence tests for "hedge funds are not less predictable" (third review).

Failing to reject a difference is not evidence of no difference. Two one-sided
tests (TOST) at the 5% level reject "the difference is at least delta" when
the 90% bootstrap interval of the difference lies inside [-delta, +delta]. For
each hedge-fund sample against each comparison sample we report the 90%
interval of the difference in mean per-fund gain (comparison minus hedge
fund) and the smallest margin delta for which equivalence holds, plus whether
it holds at delta = 3 and 5 points. Funds are resampled within each sample
(10,000 draws), as in compare_samples.py.

Output: experiments/equivalence.csv
Usage:  .venv/bin/python src/equivalence.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(11)
B = 10_000


def gains(folder: str) -> np.ndarray:
    d = pd.read_csv(ROOT / folder / "rq1_per_fund.csv")
    return (d["lightgbm"] - d["majority"]).to_numpy() * 100


def boot_mean(x: np.ndarray) -> np.ndarray:
    return x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)


def main():
    S = {"hand-picked": "experiments", "Form ADV": "experiments_adv", "long-only": "experiments_longonly",
         "N-PORT funds": "experiments_nport", "N-PORT families": "experiments_nportparent"}
    S = {k: gains(v) for k, v in S.items() if (ROOT / v / "rq1_per_fund.csv").exists()}
    rows = []
    for hf in ["hand-picked", "Form ADV"]:
        for cmp_ in [k for k in S if k not in ("hand-picked", "Form ADV")]:
            d = boot_mean(S[cmp_]) - boot_mean(S[hf])
            lo, hi = np.percentile(d, [5, 95])
            margin = max(abs(lo), abs(hi))
            rows.append({"hedge_sample": hf, "comparison": cmp_,
                         "diff_points": S[cmp_].mean() - S[hf].mean(), "ci90_low": lo, "ci90_high": hi,
                         "equivalence_margin": margin, "equivalent_at_3": margin < 3, "equivalent_at_5": margin < 5})
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "experiments" / "equivalence.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
