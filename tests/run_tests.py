"""Automated checks (run from repo root: python tests/run_tests.py [--full]).
No external test framework. Each check prints PASS/FAIL; exit code 1 on any failure.
--full also regenerates paper/numbers.tex and checks it is byte-identical."""
import shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import build_labels as BL
from rq1_extra import split_half_shares
PROC = ROOT / "data" / "processed"
fails = 0


def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name); fails += (not ok)


if not (PROC / "labels.parquet").exists():
    sys.exit("SKIP: data/processed is not in the repository (built from SEC data). Run ./reproduce_all.sh download pipeline first.")
L = pd.read_parquet(PROC / "labels.parquet")
c = L[L["kind"] == "change"]
check("labels: BUY iff change > +1%", ((c.label == "BUY") == (c.change_pct > BL.TOL)).all())
check("labels: SELL iff change < -1%", ((c.label == "SELL") == (c.change_pct < -BL.TOL)).all())

T = pd.read_parquet(PROC / "features.parquet", columns=["fund", "cusip", "q", "period", "y", "act_lag1"])
prev = T[["fund", "cusip", "q", "y"]].assign(q=lambda d: d.q + 1).rename(columns={"y": "y_prev"})
M = T.merge(prev, on=["fund", "cusip", "q"], how="inner")
check("features: act_lag1 equals the label one quarter earlier (no quarter-t data)", (M.act_lag1 == M.y_prev).mean() > 0.999)

import baselines as B
tr, te = T[T.period <= B.TRAIN_END], T[T.period > B.VAL_END]
check("split: training ends before validation and test", tr.period.max() < te.period.min())

toy = pd.DataFrame({"fund": ["a"] * 8, "q": [1] * 8, "y": [2, 2, 0, 0, 2, 0, 2, 0]})
b, s = split_half_shares(toy)
h = np.random.default_rng(0).integers(0, 2, len(toy))
ok = all(np.isclose(b[i], (toy.y[h != h[i]] == 2).mean()) for i in range(len(toy)) if (h != h[i]).any())
check("oracle: split-half share excludes the row's own half (no own label)", ok)

if "--full" in sys.argv:
    nt = ROOT / "paper" / "numbers.tex"; bak = nt.with_suffix(".bak"); shutil.copy(nt, bak)
    subprocess.run([sys.executable, "make_numbers.py"], cwd=ROOT / "src", check=True, capture_output=True)
    check("numbers.tex regenerates byte-identically", nt.read_bytes() == bak.read_bytes()); bak.unlink()
sys.exit(1 if fails else 0)
