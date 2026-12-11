"""All filers' pre-2013 13F holdings, for the universe and implied prices.

The universe (top 500 stocks by institutional value) and the implied prices
used for split detection need every 13F filer, not only our funds. For each
quarterly EDGAR full index from 2004Q1 on, this lists every 13F-HR filing,
downloads it, parses it with
legacy_13f.parse, and writes per-quarter aggregates:

  data/processed/legacy_implied_prices.parquet  cusip, period, implied_price,
                                                n_holders, inst_value_usd
  data/processed/legacy_issuers.parquet         cusip, issuer (most common)

These have the columns of implied_prices.parquet, so build_universe.py can be
run on them unchanged. Resumable per quarter (agg_YYYYqQ.parquet in data/raw/13f_legacy_all/).

Usage: EDGAR_IDENTITY="..." .venv/bin/python src/legacy_13f_all.py [first_year] [last_year]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import edgar
from legacy_13f import parse

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "raw" / "13f_legacy_all"
PROC = ROOT / "data" / "processed"
Y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2004
Y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2013


def index_rows(s, y: int, q: int) -> list[tuple[str, str]]:
    t = edgar.get(s, f"https://www.sec.gov/Archives/edgar/full-index/{y}/QTR{q}/form.idx").text
    if "\n13F-HR " not in t:  # some full-index files are served empty (e.g. 2012Q2): rebuild from daily indexes
        base = f"https://www.sec.gov/Archives/edgar/daily-index/{y}/QTR{q}/"
        names = [i["name"] for i in edgar.get(s, base + "index.json").json()["directory"]["item"]
                 if i["name"].startswith("form.") and i["name"].endswith(".idx")]
        t = "\n".join(edgar.get(s, base + n).text for n in names)
    out = []
    for line in t.splitlines():
        if line.startswith("13F-HR ") and not line.startswith("13F-HR/A"):
            path = line.split()[-1]
            if path.endswith(".txt"):
                out.append((line[12:74].strip(), path))
    return out


def report_period(text: str) -> pd.Timestamp | None:
    for line in text[:4000].splitlines():
        if "CONFORMED PERIOD OF REPORT" in line:
            v = line.split(":")[-1].strip()
            try:
                return pd.Timestamp(v)
            except ValueError:
                return None
    return None


def cusip_ok(c: str) -> bool:
    """CUSIP check digit (modulus 10, double-add-double)."""
    if len(c) != 9:
        return False
    tot = 0
    for i, ch in enumerate(c[:8]):
        v = int(ch) if ch.isdigit() else (ord(ch) - 55 if ch.isalpha() else {"*": 36, "@": 37, "#": 38}.get(ch, -100))
        if v < 0:
            return False
        if i % 2:
            v *= 2
        tot += v // 10 + v % 10
    return str((10 - tot % 10) % 10) == c[8]


def fix_units(D: pd.DataFrame):
    """Some filers report VALUE in dollars instead of thousands (or shares in
    thousands). Per filer, compare its implied prices (value*1000/shares) with
    the cross-filer median for the same stock; if the filer's median ratio is
    near 1000 or 1/1000, rescale its values; if it is off by another large
    factor, drop the filer for that quarter."""
    D = D.copy()
    for c in ("shares", "value_k"):  # parsed text can hold absurd ints; float avoids overflow
        D[c] = pd.to_numeric(D[c].astype(str), errors="coerce").astype(float)
    D = D[(D["shares"] > 0) & (D["shares"] < 1e13) & (D["value_k"] >= 0) & (D["value_k"] < 1e13)].copy()
    D["value_k"] = D["value_k"].astype(float)
    D["px"] = D["value_k"] * 1000.0 / D["shares"]
    med = D.groupby("cusip")["px"].median().rename("px_med")
    D = D.join(med, on="cusip")
    D["px"] = pd.to_numeric(D["px"], errors="coerce").astype(float)
    D["px_med"] = pd.to_numeric(D["px_med"], errors="coerce").astype(float).where(lambda x: x > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        D["lr"] = np.log10(D["px"] / D["px_med"]).replace([np.inf, -np.inf], np.nan)
    f = D.groupby("filer")["lr"].median()
    up, down = f.between(2.5, 3.5), f.between(-3.5, -2.5)
    bad = f.abs().between(0.7, 2.5) | (f.abs() > 3.5)
    D.loc[D["filer"].isin(f[up].index), "value_k"] /= 1000.0
    D.loc[D["filer"].isin(f[down].index), "value_k"] *= 1000.0
    D = D[~D["filer"].isin(f[bad].index)]
    st = {"filers": int(len(f)), "rescaled_div1000": int(up.sum()), "rescaled_x1000": int(down.sum()),
          "dropped_inconsistent": int(bad.sum())}
    return D.drop(columns=["px", "px_med", "lr"]), st


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    s = edgar.session()
    agg = []
    for y in range(Y0, Y1 + 1):
        for q in range(1, 5):
            if (y, q) > (2013, 2):
                break
            part = CACHE / f"agg_{y}q{q}.parquet"
            if part.exists():
                agg.append(pd.read_parquet(part))
                continue
            rows = index_rows(s, y, q)
            print(f"{y}Q{q}: {len(rows):,} 13F-HR filings", flush=True)
            frames = []
            for i, (_, path) in enumerate(rows):
                try:  # parsed in memory; raw text is not kept (disk space)
                    text = edgar.get(s, "https://www.sec.gov/Archives/" + path).text
                except Exception as e:  # noqa: BLE001
                    print("  fail", path, e, flush=True)
                    continue
                per = report_period(text)
                d = parse(text)
                if per is None or d.empty:
                    continue
                d = d.groupby("cusip", as_index=False).agg(issuer=("issuer", "first"), value_k=("value_k", "sum"), shares=("shares", "sum"))
                d["period"] = per
                d["filer"] = path.split("/")[2]
                frames.append(d)
                if i % 500 == 0:
                    print(f"  {i:,}/{len(rows):,}", flush=True)
            D = pd.concat(frames, ignore_index=True)
            D = D.drop_duplicates(["filer", "period", "cusip"], keep="last")
            D, st = fix_units(D)
            st.update(year=y, quarter=q, filings=len(rows), parsed_filings=D["filer"].nunique(),
                      rows=len(D), bad_check_digit=float((~D["cusip"].map(cusip_ok)).mean()))
            pd.DataFrame([st]).to_csv(CACHE / f"qc_{y}q{q}.csv", index=False)
            print("  qc", st, flush=True)
            A = D.groupby(["cusip", "period"]).agg(value_k=("value_k", "sum"), shares=("shares", "sum"),
                                                     n_holders=("filer", "nunique"),
                                                     issuer=("issuer", lambda x: x.mode().iat[0])).reset_index()
            A.to_parquet(part, index=False)
            agg.append(A)
    A = pd.concat(agg, ignore_index=True)
    A = A.groupby(["cusip", "period"]).agg(value_k=("value_k", "sum"), shares=("shares", "sum"),
                                           n_holders=("n_holders", "sum"), issuer=("issuer", "first")).reset_index()
    A["inst_value_usd"] = A["value_k"] * 1000.0
    A["implied_price"] = A["inst_value_usd"] / A["shares"].where(A["shares"] > 0)
    A[["cusip", "period", "implied_price", "n_holders", "inst_value_usd"]].to_parquet(PROC / "legacy_implied_prices.parquet", index=False)
    A[["cusip", "issuer"]].drop_duplicates("cusip").to_parquet(PROC / "legacy_issuers.parquet", index=False)
    print("stock-quarters", len(A), "periods", A["period"].nunique())


if __name__ == "__main__":
    main()
