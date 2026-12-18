"""Pre-specified (STATUS.md 2026-12-17, TOST): equivalence bounds for "other public features add little
beyond habit and mechanics". From <EXP>/mech_nonlinear_preds.parquet, per-fund accuracy difference
G(M+X) - G(M); 90% fund-bootstrap interval (10,000 draws). TOST at 5% rejects |diff| >= delta when the
90% interval lies inside [-delta, delta]; we report the smallest such delta. Also the median fund's gain
(LightGBM over fund majority) with its 90% interval. Writes experiments/tost_extra.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = [("hand-picked", ""), ("Form ADV", "_adv"), ("Form ADV incl. late filings", "_advlate"), ("long-only", "_longonly"), ("N-PORT", "_nport")]
rng = np.random.default_rng(0)
rows = []
for name, suf in SAMPLES:
    p = ROOT / f"experiments{suf}" / "mech_nonlinear_preds.parquet"
    if not p.exists():
        print("skip", name); continue
    D = pd.read_parquet(p)
    a = lambda c: (D[c] == D.y).groupby(D.fund).mean() * 100
    for meas, v, stat in [("extra information G(M+X)-G(M)", (a("pred_gmx") - a("pred_gm")).to_numpy(), np.mean),
                          ("median fund gain (LightGBM - majority)", (a("pred_lightgbm") - a("pred_majority")).to_numpy(), np.median)]:
        bs = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(10000)])
        lo, hi = np.percentile(bs, [5, 95])
        rows.append({"sample": name, "measure": meas, "value": stat(v), "lo90": lo, "hi90": hi,
                     "min_equiv_margin": max(abs(lo), abs(hi)), "funds": len(v)})
R = pd.DataFrame(rows)
R.to_csv(ROOT / "experiments" / "tost_extra.csv", index=False)
print(R.round(2).to_string(index=False))
