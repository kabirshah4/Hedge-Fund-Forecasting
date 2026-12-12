"""Replication of Cohen, Lu and Nguyen (2026) on free SEC data, step 1: download
pre-N-PORT holdings filings (N-Q, N-CSR, N-CSRS, 2004-2019) for the N-PORT
sample's series (data/fund_list_nport.csv).

For each registrant CIK it lists the filings from the EDGAR submissions API
(including older pages), reads each filing's SGML header for its SERIES-ID
list, and records every filing that covers a target series. The primary
document is saved for all of them (multi-series filings are split later).
Resumable: skips files already on disk. One SEC downloader at a time.

Output: data/raw/nq/filings.csv, data/raw/nq/docs/<accession>.htm
Usage:  EDGAR_IDENTITY="Name email" python src/nq_download.py
"""
import gzip
import os
import re
import sys
from pathlib import Path

import pandas as pd

import edgar

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "nq"
DOCS = OUT / "docs"
FORMS = {"N-Q", "N-CSR", "N-CSRS", "N-Q/A", "N-CSR/A", "N-CSRS/A"}


def filings_for(s, cik: str) -> pd.DataFrame:
    j = edgar.get(s, f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    parts = [j["filings"]["recent"]]
    for f in j["filings"].get("files", []):
        parts.append(edgar.get(s, f"https://data.sec.gov/submissions/{f['name']}").json())
    rows = []
    for p in parts:
        for form, d, a, doc in zip(p["form"], p["filingDate"], p["accessionNumber"], p["primaryDocument"]):
            if form in FORMS and "2004-01-01" <= d <= "2019-12-31":
                rows.append({"cik": cik, "form": form, "date": d, "acc": a, "doc": doc})
    return pd.DataFrame(rows)


def series_of(s, cik: str, acc: str) -> list[str]:
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}-index.htm"
    t = edgar.get(s, url).text
    return sorted(set(re.findall(r"S\d{9}", t)))


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(ROOT / "data" / "fund_list_nport.csv", dtype=str)
    F["series"] = F["fund"].str.split().str[0]
    targets = F.groupby("ciks")["series"].apply(set).to_dict()
    log = OUT / "filings.csv"
    done = pd.read_csv(log, dtype=str) if log.exists() else pd.DataFrame(columns=["acc"])
    seen = set(done["acc"])
    s = edgar.session()
    start = int(os.environ.get("NQ_START", "0"))  # skip trusts already fully scanned
    for i, (cik, want) in enumerate(targets.items()):
        if i < start:
            continue
        try:
            L = filings_for(s, cik.zfill(10))
        except Exception as e:  # noqa: BLE001
            print(f"[{i}] {cik} listing failed: {e}", flush=True)
            continue
        new = []
        for r in L.itertuples():
            if r.acc in seen:
                continue
            try:
                ser = series_of(s, r.cik, r.acc)
                hit = sorted(want & set(ser))
                if hit:
                    path = DOCS / f"{r.acc}.htm.gz"
                    if not path.exists() and not (DOCS / f"{r.acc}.htm").exists():
                        url = f"https://www.sec.gov/Archives/edgar/data/{int(r.cik)}/{r.acc.replace('-', '')}/{r.doc}"
                        path.write_bytes(gzip.compress(edgar.get(s, url).text.encode()))
                new.append({"cik": r.cik, "form": r.form, "date": r.date, "acc": r.acc, "doc": r.doc,
                            "n_series": len(ser), "targets": ";".join(hit)})
            except Exception as e:  # noqa: BLE001
                print(f"[{i}] {r.acc} failed: {e}", flush=True)
            seen.add(r.acc)
        if new:
            pd.DataFrame(new).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(f"[{i + 1}/{len(targets)}] {cik}: {len(L)} filings, {len(new)} new", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
