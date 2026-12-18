"""Pre-specified (STATUS.md R9, E2a): rebuild the stock universe from 13F reports filed by the 45-day deadline only.
Writes data/processed_ontime/implied_prices.parquet (+ cusip_map copy); then run
UNIV_DIR=processed_ontime .venv/bin/python src/build_universe.py and src/ontime_compare.py."""
import io, shutil, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw" / "13f", ROOT / "data" / "processed_ontime"
DOLLARS_FROM = pd.Timestamp("2023-01-03")


def read(zf, table, cols):
    name = next(n for n in zf.namelist() if n.upper().endswith(table))
    with zf.open(name) as f:
        return pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"), sep="\t", usecols=lambda c: c in cols, dtype=str,
                           on_bad_lines="skip", quoting=3)


def prices(z):
    with zipfile.ZipFile(z) as zf:
        sub = read(zf, "SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "SUBMISSIONTYPE", "PERIODOFREPORT"])
        info = read(zf, "INFOTABLE.TSV", ["ACCESSION_NUMBER", "CUSIP", "VALUE", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
    sub = sub[sub.SUBMISSIONTYPE.str.startswith("13F-HR", na=False)]
    sub["PERIOD"] = pd.to_datetime(sub.PERIODOFREPORT, format="%d-%b-%Y", errors="coerce")
    sub["FILING_DATE"] = pd.to_datetime(sub.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    sub = sub.dropna(subset=["PERIOD", "FILING_DATE"])
    due = (sub.PERIOD + pd.Timedelta(days=45)).map(lambda d: d if d.weekday() < 5 else d + pd.offsets.BDay(1))
    n_all = len(sub); sub = sub[sub.FILING_DATE <= due]
    info = info[(info.SSHPRNAMTTYPE == "SH") & info.PUTCALL.isna()]
    info = info.assign(shares=pd.to_numeric(info.SSHPRNAMT, errors="coerce"), value=pd.to_numeric(info.VALUE, errors="coerce"),
                       CUSIP=info.CUSIP.str.upper().str.strip()).dropna(subset=["shares", "value"])
    info = info[(info.shares > 0) & (info.CUSIP.str.len() == 9)]
    unit = pd.Series(np.where(sub.FILING_DATE >= DOLLARS_FROM, 1.0, 1000.0), index=sub.ACCESSION_NUMBER.values)
    info = info[info.ACCESSION_NUMBER.isin(unit.index)]
    if info.empty:
        print(f"{z.name}: no on-time holdings", flush=True); return None
    info["value_usd"] = info.value.astype(float) * info.ACCESSION_NUMBER.map(unit).astype(float)
    pr = info.merge(sub[["ACCESSION_NUMBER", "PERIOD"]], on="ACCESSION_NUMBER")
    pr = pr.assign(price=pr.value_usd / pr.shares); pr = pr[(pr.price > 0) & (pr.price < 1e6)]
    P = pr.groupby(["CUSIP", "PERIOD"]).agg(implied_price=("price", "median"), n_holders=("price", "size")).reset_index()
    pr = pr.merge(P[["CUSIP", "PERIOD", "implied_price"]], on=["CUSIP", "PERIOD"])
    r = pr.price / pr.implied_price; c = pr[(r > 0.2) & (r < 5)]
    inst = c.assign(v=c.shares * c.implied_price).groupby(["CUSIP", "PERIOD"]).v.sum().rename("inst_value_usd").reset_index()
    print(f"{z.name}: kept {len(sub):,} of {n_all:,} reports (on time)", flush=True)
    return P.merge(inst, on=["CUSIP", "PERIOD"], how="left")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    P = pd.concat([x for x in (prices(z) for z in sorted(RAW.glob("*.zip"))) if x is not None]).sort_values("n_holders").drop_duplicates(["CUSIP", "PERIOD"], keep="last")
    P.rename(columns={"CUSIP": "cusip", "PERIOD": "period"}).to_parquet(OUT / "implied_prices.parquet", index=False)
    shutil.copy(ROOT / "data" / "processed" / "cusip_map.parquet", OUT / "cusip_map.parquet")
    print("done", len(P))
