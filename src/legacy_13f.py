"""Pre-2013 13F holdings from the raw text filings (extends history back).

The SEC's structured 13F data sets start in 2013Q2. Before that, 13F-HR
information tables were filed as free text. For each fund in the sample this
script lists its 13F-HR filings (EDGAR submissions API, including older
pages), downloads the complete submission text, and parses holding rows with a
CUSIP regex: CUSIP, value (thousands of dollars), shares, "SH". Rows with
PUT/CALL or PRN are dropped, as in build_holdings.py. Amendments that restate
(13F-HR/A) are ignored; the latest original filing per period is kept.

Output: <PROC>/holdings_legacy.parquet with the columns of holdings.parquet
(fund, cik, period, cusip, issuer, shares, value_usd, filed) for periods before
2013-06-30, plus legacy_parse_stats.csv (rows parsed per filing) so parse
coverage can be audited.

Usage: EDGAR_IDENTITY="..." [SAMPLE=adv] .venv/bin/python src/legacy_13f.py [first_year]
"""

import re
import sys
from pathlib import Path

import pandas as pd

import edgar
import sample as SMP
from build_holdings import fund_ids

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "raw" / "13f_legacy"
FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 2004
LAST_PERIOD = pd.Timestamp("2013-03-31")

ROW = re.compile(
    r"^(?P<issuer>.*?)\b(?P<cusip>[0-9A-Z]{6}[0-9A-Z]{2}[0-9])\b[\s$]+(?P<value>\d[\d,]*)\s+(?P<shares>\d[\d,]*)(?:\s+(?P<kind>SH|PRN)\b)?",
    re.I,
)


def filings(s, cik: str) -> list[tuple[str, str, str]]:
    base = "https://data.sec.gov/submissions/"
    j = edgar.get(s, f"{base}CIK{int(cik):010d}.json").json()
    blocks = [j["filings"]["recent"]] + [edgar.get(s, base + f["name"]).json() for f in j["filings"].get("files", [])]
    out = []
    for b in blocks:
        for form, acc, rep, fd in zip(b["form"], b["accessionNumber"], b["reportDate"], b["filingDate"]):
            if form == "13F-HR" and rep and FIRST <= int(rep[:4]) and pd.Timestamp(rep) <= LAST_PERIOD:
                out.append((acc, rep, fd))
    return out


def parse(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        if re.search(r"\b(PUT|CALL)\b", line, re.I):
            continue
        m = ROW.search(line)
        if m and (m["kind"] or "SH").upper() == "SH":
            rows.append((m["cusip"].upper(), re.sub(r"\s+", " ", m["issuer"]).strip()[:40], int(m["value"].replace(",", "")), int(m["shares"].replace(",", ""))))
    return pd.DataFrame(rows, columns=["cusip", "issuer", "value_k", "shares"])


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    s = edgar.session()
    out, stats = [], []
    ids = fund_ids()
    for cik, (fund, _) in ids.items():
        try:
            fl = filings(s, cik)
        except Exception as e:  # noqa: BLE001
            print("skip", fund, e, flush=True)
            continue
        latest = {}
        for acc, rep, fd in fl:  # newest first in the API; keep first seen per period
            latest.setdefault(rep, (acc, fd))
        for rep, (acc, fd) in latest.items():
            path = CACHE / f"{acc}.txt"
            if not path.exists():
                url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}.txt"
                try:
                    path.write_text(edgar.get(s, url).text, encoding="latin-1", errors="replace")
                except Exception as e:  # noqa: BLE001
                    print("fail", url, e, flush=True)
                    continue
            df = parse(path.read_text(encoding="latin-1"))
            stats.append((fund, cik, rep, acc, len(df)))
            if df.empty:
                continue
            df = df.groupby("cusip", as_index=False).agg(issuer=("issuer", "first"), value_k=("value_k", "sum"), shares=("shares", "sum"))
            df["fund"], df["cik"], df["period"], df["filed"] = fund, cik, pd.Timestamp(rep), pd.Timestamp(fd)
            df["value_usd"] = df.pop("value_k") * 1000.0
            out.append(df)
        print(fund, len(latest), "filings", flush=True)
    H = pd.concat(out, ignore_index=True)[["fund", "cik", "period", "cusip", "issuer", "shares", "value_usd", "filed"]]
    H.to_parquet(SMP.PROC / "holdings_legacy.parquet", index=False)
    pd.DataFrame(stats, columns=["fund", "cik", "period", "accession", "rows"]).to_csv(SMP.PROC / "legacy_parse_stats.csv", index=False)
    print("rows", len(H), "funds", H["fund"].nunique(), "periods", H["period"].nunique())


if __name__ == "__main__":
    main()
