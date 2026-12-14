"""Frozen holdout (pre-registered 2026-12-14): fetch each sample fund's 13F-HR information table for
report period 2026-09-30 from EDGAR (filed by 2026-11-14, after our data end). Common shares only
(no options, no principal amounts), same unit rule as build_holdings (values are in dollars since 2023).
If a fund filed several 13F-HR for the period (e.g. a restatement 13F-HR/A), the latest original
13F-HR is used and amendments that add positions are appended, as in the main pipeline.
Usage: SAMPLE=adv python fetch_holdout.py   (and with SAMPLE unset for the hand-picked sample)
Output: data/raw/holdout_2026q3/holdings_<sample>.parquet"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

import edgar
import sample as SMP

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "holdout_2026q3"; OUT.mkdir(parents=True, exist_ok=True)
PERIOD = "2026-09-30"


def strip(tag):
    return tag.split("}")[-1]


def parse_infotable(xml_text):
    root = ET.fromstring(xml_text.encode() if isinstance(xml_text, str) else xml_text)
    rows = []
    for it in root.iter():
        if strip(it.tag) != "infoTable":
            continue
        d = {strip(c.tag): c for c in it}
        sh = {strip(c.tag): (c.text or "").strip() for c in d["shrsOrPrnAmt"]} if "shrsOrPrnAmt" in d else {}
        if sh.get("sshPrnamtType", "SH") != "SH" or ("putCall" in d and (d["putCall"].text or "").strip()):
            continue
        rows.append({"issuer": (d["nameOfIssuer"].text or "").strip(), "cusip": (d["cusip"].text or "").strip().upper(),
                     "value_usd": float(d["value"].text), "shares": float(sh.get("sshPrnamt", "nan"))})
    return rows


def main():
    FL = pd.read_csv(SMP.FUND_LIST, dtype=str)
    FL = FL[FL["include"].isin(["yes"])]
    s = edgar.session(); out, log = [], []
    for r in FL.itertuples():
        for cik in str(r.ciks).split(";"):
            cik = cik.strip().zfill(10)
            try:
                sub = edgar.get(s, f"https://data.sec.gov/submissions/CIK{cik}.json").json()
            except Exception as e:
                log.append((r.fund, cik, f"submissions error {e}")); continue
            rec = pd.DataFrame(sub["filings"]["recent"])
            rec = rec[rec["form"].isin(["13F-HR", "13F-HR/A"]) & (rec["reportDate"] == PERIOD)]
            if rec.empty:
                log.append((r.fund, cik, "no 2026Q3 13F-HR")); continue
            orig = rec[rec.form == "13F-HR"].sort_values("filingDate").tail(1)
            amend = rec[(rec.form == "13F-HR/A") & (rec.filingDate >= (orig.filingDate.iloc[0] if len(orig) else "0"))]
            for f in pd.concat([orig, amend]).itertuples():
                acc = f.accessionNumber.replace("-", "")
                idx = edgar.get(s, f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/index.json").json()
                xmls = [i["name"] for i in idx["directory"]["item"] if i["name"].lower().endswith(".xml") and "primary_doc" not in i["name"].lower()]
                for x in xmls:
                    txt = edgar.get(s, f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{x}").text
                    if "infoTable" not in txt:
                        continue
                    rows = parse_infotable(txt)
                    for z in rows:
                        z.update(fund=r.fund, cik=cik, period=pd.Timestamp(PERIOD), filed=pd.Timestamp(f.filingDate), form=f.form)
                    out += rows
                log.append((r.fund, cik, f"{f.form} {f.filingDate}"))
            print(r.fund, flush=True)
    H = pd.DataFrame(out)
    tag = SMP.SAMPLE or "main"
    H.to_parquet(OUT / f"holdings_{tag}.parquet", index=False)
    pd.DataFrame(log, columns=["fund", "cik", "status"]).to_csv(OUT / f"fetch_log_{tag}.csv", index=False)
    print(len(H), "rows;", H.fund.nunique(), "funds")


if __name__ == "__main__":
    main()
