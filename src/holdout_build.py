"""Frozen 2026Q3 holdout, step 2 (pre-registered 2026-12-14): build quarter-2026Q3 labels for positions held
at 2026Q2, append them to a copy of the sample, and recompute features with the unchanged build_features.py.
Labels follow build_labels: change = shares_Q3 / (shares_Q2 adjusted for splits) - 1, BUY above +1%,
SELL below -1%, full exits are SELL; universe membership is the 2026Q2 universe (known at t-1).
Splits: Yahoo split data ends with our price data (2026-06-30), so splits in 2026Q3 are detected with
build_labels.split_factors on the two-signal rule (median share ratio across our funds and median price
change from the funds' own reported values), as the main pipeline does for stocks without Yahoo splits.
Usage: python holdout_build.py adv   |   python holdout_build.py main
Writes data/processed_<base>ho/{labels,holdings,features}.parquet (+ shared symlinks)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
base = sys.argv[1] if len(sys.argv) > 1 else "adv"
src = ROOT / "data" / ("processed" if base == "main" else f"processed_{base}")
name = f"{base}ho"
dst = ROOT / "data" / f"processed_{name}"; dst.mkdir(exist_ok=True)
os.environ["SAMPLE"] = name
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_labels as BL  # noqa: E402

Q3 = pd.Timestamp("2026-09-30"); Q2 = pd.Timestamp("2026-06-30")
H = pd.read_parquet(src / "holdings.parquet")
N = pd.read_parquet(ROOT / "data" / "raw" / "holdout_2026q3" / f"holdings_{base}.parquet")
N = N.groupby(["fund", "cik", "period", "cusip"], as_index=False).agg(issuer=("issuer", "first"), shares=("shares", "sum"),
                                                                      value_usd=("value_usd", "sum"), filed=("filed", "max"))
funds_q3 = set(N.fund)
prev = H[(H.period == Q2)].groupby(["fund", "cik", "cusip"], as_index=False).agg(issuer=("issuer", "first"),
                                                                               shares_prev=("shares", "sum"), v_prev=("value_usd", "sum"))
prev = prev[prev.fund.isin(funds_q3)]
cur = N.groupby(["fund", "cusip"], as_index=False).agg(shares=("shares", "sum"), v_cur=("value_usd", "sum"))
D = prev.merge(cur, on=["fund", "cusip"], how="left").fillna({"shares": 0.0, "v_cur": 0.0})
# split detection (two signals) on positions held in both quarters
both = D[(D.shares > 0) & (D.shares_prev > 0)].copy()
both["r"] = both.shares / both.shares_prev
both["q_ratio"] = (both.v_cur / both.shares) / (both.v_prev / both.shares_prev)
both["q"] = 0
k = BL.split_factors(both[["cusip", "q", "r", "q_ratio"]].reset_index(drop=True))
kmap = {c: v for (c, _), v in k.items()}
D["split_factor"] = D.cusip.map(kmap).fillna(1.0); D["split_source"] = np.where(D.cusip.isin(kmap), "detected", "none")
D["shares_prev_adj"] = D.shares_prev * D.split_factor
D["change_pct"] = D.shares / D.shares_prev_adj - 1
D["kind"] = np.where(D.shares == 0, "full exit", "change")
D["label"] = np.select([D.change_pct > BL.TOL, D.change_pct < -BL.TOL], ["BUY", "SELL"], "HOLD")
D.loc[D.kind == "full exit", "label"] = "SELL"
U = pd.read_parquet(src / "universe.parquet", columns=["period", "cusip"])
D = D[D.cusip.isin(set(U[U.period == Q2].cusip))]
D["period"] = Q3
L = pd.read_parquet(src / "labels.parquet")
cols = L.columns.tolist()
newL = D.assign(**{c: np.nan for c in cols if c not in D.columns})[cols]
pd.concat([L, newL], ignore_index=True).to_parquet(dst / "labels.parquet", index=False)
newH = N.assign(**{c: np.nan for c in H.columns if c not in N.columns})[H.columns.tolist()]
pd.concat([H, newH], ignore_index=True).to_parquet(dst / "holdings.parquet", index=False)
for f in os.listdir(src):
    if f.endswith(".parquet") and f not in ("labels.parquet", "holdings.parquet", "features.parquet") and not (dst / f).exists():
        (dst / f).symlink_to((src / f).resolve())
fl = ROOT / "data" / ("fund_list.csv" if base == "main" else f"fund_list_{base}.csv")
shutil.copy(fl, ROOT / "data" / f"fund_list_{name}.csv")
print(f"{len(D)} holdout positions, {D.fund.nunique()} funds; labels:", D.label.value_counts(normalize=True).round(3).to_dict(),
      "; splits detected:", len(kmap))
subprocess.run([sys.executable, "build_features.py"], cwd=Path(__file__).resolve().parent, env={**os.environ, "SAMPLE": name}, check=True)
