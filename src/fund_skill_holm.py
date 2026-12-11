"""Pre-specified (docs/decisions.md, 2026-12-10): one primary fund-skill test
per sample (hand-picked, Form ADV, long-only), Holm-corrected across the three.
Reads experiments_{long,adv_long,longonly_long}/fund_skill.csv and writes
experiments/fund_skill_holm.csv.

Usage: .venv/bin/python src/fund_skill_holm.py
"""
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = [("hand-picked", "experiments_long"), ("Form ADV", "experiments_adv_long"),
           ("long-only", "experiments_longonly_long")]
PRIMARY = "primary: FM slope on UNPRED (controls)"

rows = []
for name, d in SAMPLES:
    f = ROOT / d / "fund_skill.csv"
    if not f.exists():
        raise SystemExit(f"missing {f}: run fund_skill.py for every sample first")
    r = pd.read_csv(f).set_index("test").loc[PRIMARY]
    rows.append({"sample": name, "slope": r["estimate"], "t": r["t"], "p": r["p"],
                 "years": int(r["years"]), "fund_years": int(r["fund_years"])})
R = pd.DataFrame(rows)
R["p_holm"] = multipletests(R["p"], method="holm")[1]
R.to_csv(ROOT / "experiments" / "fund_skill_holm.csv", index=False)
print(R.round(3).to_string(index=False))
