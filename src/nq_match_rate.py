"""Replication step 4: quarterly holdings for SAMPLE=nq_long (design in
STATUS.md, 2026-12-11 evening). Rows come from split/<acc>.parquet for
multi-series filings and parsed/<acc>.parquet for single-series ones; names
are matched to CUSIPs (nq_match), value = shares x 13F implied price, and
N-Q/N-CSR holdings up to 2019Q3 are joined to N-PORT holdings from 2019Q4.
When several filings report one fund-quarter, the latest filing wins.

Writes experiments_nqv2_long/match_rate_by_fund.csv (per-fund CUSIP match rate, N-Q era).
Usage: SAMPLE=nq_long python src/nq_build.py
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("SAMPLE", "nq_long")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nq_match as M
import nq_parse as P
import sample as SMP

ROOT = Path(__file__).resolve().parent.parent
NQ = ROOT / "data" / "raw" / "nq"
CUT = pd.Timestamp("2019-09-30")


def main():
    FL = pd.read_csv(ROOT / "data" / "fund_list_nport.csv", dtype=str)
    full = {f.split()[0]: f for f in FL["fund"]}
    F = pd.read_csv(NQ / "filings.csv", dtype=str).drop_duplicates("acc").dropna(subset=["targets"])
    parts = []
    for r in F.itertuples():
        if int(r.n_series) == 1:
            p = NQ / "parsed" / f"{r.acc}.parquet"
            if not p.exists():
                continue
            h = pd.read_parquet(p)
            if h.empty:
                continue
            h["series"] = r.targets.split(";")[0]
        else:
            p = NQ / "split" / f"{r.acc}.parquet"
            if not p.exists():
                continue
            h = pd.read_parquet(p)
            if h.empty:
                continue
        h["acc"], h["filed"], h["cik"], h["period"] = r.acc, pd.Timestamp(r.date), r.cik, P.report_date(r.date)
        parts.append(h)
    H = pd.concat(parts, ignore_index=True)
    H = H[(H["period"] <= CUT) & ~H["name"].str.contains(M.BOND)]
    # latest filing per fund-quarter
    last = H.groupby(["series", "period"])["filed"].transform("max")
    H = H[H["filed"] == last]
    H["k"] = H["name"].map(M.norm)
    Q, G = M.quarter_map(), M.issuer_map()
    idx = pd.MultiIndex.from_arrays([H["period"], H["k"]])
    H["cusip"] = pd.Series(Q.reindex(idx).to_numpy(), index=H.index).fillna(H["k"].map(G))
    print(f"N-Q rows {len(H)}, CUSIP matched {H['cusip'].notna().mean():.1%}")
    H["fund"] = H["series"].map(full)
    R = H.groupby("fund")["cusip"].apply(lambda s: s.notna().mean()).rename("match_rate").reset_index()
    R.to_csv(ROOT / "experiments_nqv2_long" / "match_rate_by_fund.csv", index=False)
    print(R.match_rate.describe())


if __name__ == "__main__":
    main()
