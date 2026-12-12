"""Replication step 2: parse equity holdings (issuer name, shares) from the
downloaded N-Q / N-CSR / N-CSRS documents (data/raw/nq/docs).

Heuristic: every HTML table with a header cell containing "Shares" is a
schedule of investments; the first text cell of each row is the issuer name and
the number in the Shares column is the share count. Rows under bond, option,
money-market or short headings are skipped. The report date is the quarter-end
before (filing date - 75 days). Filings covering several series are kept with
their series list; they are split by name matching later.

Output: data/raw/nq/holdings_raw.parquet
"""
import gzip
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NQ = ROOT / "data" / "raw" / "nq"
SKIP = re.compile(r"bond|note|option|money market|short|repurchase|warrant|future|swap|treasury|preferred", re.I)
NUM = re.compile(r"^\(?[\d,]+\)?$")


def to_num(x) -> float:
    t = str(x).replace("$", "").strip()
    return float(t.replace(",", "").strip("()")) if NUM.match(t) else np.nan


def parse_doc(html: str) -> pd.DataFrame:
    try:
        tables = pd.read_html(io.StringIO(html))
    except Exception:
        return pd.DataFrame()
    return parse_tables(tables)


def parse_tables(tables) -> pd.DataFrame:
    out = []
    for t in tables:
        cols = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        t = pd.concat([pd.DataFrame([cols], columns=t.columns), t], ignore_index=True)
        t = t.map(lambda x: "" if pd.isna(x) else str(x))
        hdr = None
        for i in range(min(4, len(t))):
            cells = [c.strip().lower() for c in t.iloc[i]]
            if any(c == "shares" or c.startswith("shares") for c in cells):
                hdr = i
                scol = next(j for j, c in enumerate(cells) if c.startswith("shares"))
                break
        if hdr is None:
            continue
        title = " ".join(t.iloc[0].unique()[:2]) if hdr > 0 else ""
        if SKIP.search(title):
            continue
        section_skip = False
        for i in range(hdr + 1, len(t)):
            row = list(t.iloc[i])
            name = next((c for c in row if c and c != "nan" and not NUM.match(c.replace("$", "").strip())), "")
            vals = [to_num(c) for c in row[scol:scol + 3]]
            k = next((j for j, v in enumerate(vals) if not np.isnan(v)), None)
            sh = vals[k] if k is not None else np.nan
            # reported value: first number after the shares cell (checked later
            # against shares x 13F implied price to catch misread columns)
            after = [to_num(c) for c in row[scol + (k or 0) + 1:]]
            val = next((v for v in after if not np.isnan(v)), np.nan)
            if np.isnan(sh):
                section_skip = bool(SKIP.search(name)) if name else section_skip
                continue
            if section_skip or not name or len(name) < 2:
                continue
            out.append({"name": re.sub(r"\s+", " ", name).strip(" .*()"), "shares": sh, "value": val})
    return pd.DataFrame(out)


def report_date(filed: str) -> pd.Timestamp:
    return (pd.Timestamp(filed) - pd.Timedelta(days=75)).to_period("Q").end_time.normalize()


def _one(args):
    acc, = args
    c = NQ / "parsed" / f"{acc}.parquet"
    if c.exists():
        return
    p = NQ / "docs" / f"{acc}.htm"
    if not p.exists():
        p = NQ / "docs" / f"{acc}.htm.gz"
    if not p.exists():
        return
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    parse_doc(raw.decode(errors="ignore")).to_parquet(c)


def main():
    from multiprocessing import Pool
    F = pd.read_csv(NQ / "filings.csv", dtype=str).drop_duplicates("acc")
    (NQ / "parsed").mkdir(exist_ok=True)
    with Pool(8, maxtasksperchild=20) as pool:
        jobs = [(a,) for a in F.loc[(F["n_series"] == "1") & F["targets"].notna(), "acc"]]
        for i, _ in enumerate(pool.imap_unordered(_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(i, "/", len(F), flush=True)
    parts = []
    for r in F.itertuples():
        c = NQ / "parsed" / f"{r.acc}.parquet"
        if not c.exists():
            continue
        h = pd.read_parquet(c)
        if h.empty:
            continue
        h["acc"], h["form"], h["period"] = r.acc, r.form, report_date(r.date)
        h["n_series"], h["targets"], h["cik"] = int(r.n_series), r.targets, r.cik
        parts.append(h)
    H = pd.concat(parts, ignore_index=True)
    H.to_parquet(NQ / "holdings_raw.parquet")
    print(len(F), "filings,", H["acc"].nunique(), "parsed,", len(H), "rows")


if __name__ == "__main__":
    main()
