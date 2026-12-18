"""Pre-specified (STATUS.md R9, E2b): how often our N-PORT series-quarters were refiled, and how late."""
import zipfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
ours = set(pd.read_csv(ROOT / "data" / "processed_nport" / "selection.csv").SERIES_ID)
rows = []
for z in sorted((ROOT / "data" / "raw" / "nport").glob("*_nport.zip")):
    with zipfile.ZipFile(z) as zf:
        rd = lambda t, c: pd.read_csv(zf.open(next(n for n in zf.namelist() if n.endswith(t))), sep="\t", usecols=c, dtype=str)
        s = rd("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "REPORT_DATE", "SUB_TYPE"])
        i = rd("FUND_REPORTED_INFO.tsv", ["ACCESSION_NUMBER", "SERIES_ID"])
    rows.append(i[i.SERIES_ID.isin(ours)].merge(s, on="ACCESSION_NUMBER"))
A = pd.concat(rows)
A["period"] = pd.to_datetime(A.REPORT_DATE, format="%d-%b-%Y"); A["filed"] = pd.to_datetime(A.FILING_DATE, format="%d-%b-%Y")
A = A[A.period.dt.is_quarter_end].drop_duplicates("ACCESSION_NUMBER")
g = A.groupby(["SERIES_ID", "period"])
n = g.size(); first = g.filed.min(); last = g.filed.max()
out = pd.DataFrame({"filings": n, "first": first, "last": last}).reset_index()
out["amended"] = out.filings > 1; out["lag_first"] = (out["first"] - out.period).dt.days; out["lag_last"] = (out["last"] - out.period).dt.days
out.to_csv(ROOT / "experiments" / "nport_amend.csv", index=False)
print(out.amended.mean(), out.lag_first.describe(), (out.lag_last > 60).mean(), A.SUB_TYPE.value_counts())
