"""Replication step 4: quarterly holdings for SAMPLE=nq_long (design in
STATUS.md, 2026-12-11 evening). Rows come from split/<acc>.parquet for
multi-series filings and parsed/<acc>.parquet for single-series ones; names
are matched to CUSIPs (nq_match), value = shares x 13F implied price, and
N-Q/N-CSR holdings up to 2019Q3 are joined to N-PORT holdings from 2019Q4.
When several filings report one fund-quarter, the latest filing wins.

Writes data/processed_nq_long/holdings.parquet and data/fund_list_nq.csv.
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
    shutil.copy(ROOT / "data" / "fund_list_nport.csv", SMP.FUND_LIST)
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
    H = H.dropna(subset=["cusip"])
    IP = pd.read_parquet(SMP.SHARED_DIR / "implied_prices.parquet", columns=["cusip", "period", "implied_price"])
    H = H.merge(IP, on=["cusip", "period"], how="inner")
    # value check (fixed before results): shares x 13F implied price must be
    # within a factor of 2 of the reported value, in dollars or thousands
    lr = np.log10(H["shares"] * H["implied_price"] / H["value"])
    tol = np.log10(float(os.environ.get("NQ_TOL", "2")))  # NQ_TOL=1.25: stricter sensitivity
    ok = (lr.abs() < tol) | ((lr - 3).abs() < tol)
    print(f"value check: {ok.mean():.1%} of matched rows pass")
    H = H[ok]
    H = H.groupby(["series", "period", "cusip"], as_index=False).agg(
        shares=("shares", "sum"), issuer=("name", "first"), cik=("cik", "first"), filed=("filed", "first"),
        implied_price=("implied_price", "first"))
    H["value_usd"] = H["shares"] * H["implied_price"]
    H["fund"] = H["series"].map(full)
    H = H[["fund", "cik", "period", "cusip", "issuer", "shares", "value_usd", "filed"]]
    N = pd.read_parquet(ROOT / "data" / "processed_nport" / "holdings.parquet")
    N = N[N["period"] > CUT]
    A = pd.concat([H, N], ignore_index=True)
    q = A.groupby("fund")["period"].nunique()
    keep = q[q >= 28].index
    A = A[A["fund"].isin(keep)]
    SMP.PROC.mkdir(parents=True, exist_ok=True)
    A.to_parquet(SMP.PROC / "holdings.parquet", index=False)
    print(f"funds with >= 28 quarters: {len(keep)} of {A['fund'].nunique() if len(A) else 0}; "
          f"rows {len(A)}; N-Q funds {H['fund'].nunique()}")
    print(A.groupby(A["period"].dt.year)["fund"].nunique().to_string())


if __name__ == "__main__":
    main()
