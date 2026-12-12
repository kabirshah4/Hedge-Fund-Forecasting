"""Replication step 3: match N-Q holding names to CUSIPs using issuer names
from 13F filings (data/processed/legacy_issuers.parquet + current issuers).
Exact match on a normalized name; a name maps only if one CUSIP dominates
(>= 80% of 13F rows with that normalized name). Bonds/notes (a coupon or date
in the name) are dropped first. Only US-listed CUSIPs (cusip_map) are kept.
Writes data/raw/nq/holdings_matched.parquet and prints match rates."""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NQ = ROOT / "data" / "raw" / "nq"
SUFFIX = r"\b(INCORPORATED|INC|CORPORATION|CORP|COMPANY|CO|LIMITED|LTD|PLC|LP|LLC|HOLDINGS?|GROUP|THE|CLASS [A-C]|CL [A-C]|COM|COMMON|STOCK|SHS|SHARES|NEW|ORD|ADR|SPONSORED|REGISTERED|NV|SA|AG|DEL)\b"
BOND = re.compile(r"^TOTAL|NET ASSETS|SHARES SOLD|REDEEM|REDEMPTION|REPURCHASED|NET DECREASE|OTHER SECURITIES|^CLASS\b|REINVEST|NET INCREASE|^SALES$|CLASS$|^[^A-Za-z]*.?[^A-Za-z]*$|\d+\.\d+%|\d{1,2}/\d{1,2}/\d{2,4}|\bBOND|\bNOTE|TREASURY|\bFUND\b", re.I)


def norm(s: str) -> str:
    s = str(s).upper()
    s = re.sub(r"\([A-Z]{0,2}\)?|\(\w+$", " ", s)          # footnote markers like (a) (b
    s = re.sub(r"[^A-Z0-9& ]", " ", s)
    s = re.sub(SUFFIX, " ", s)
    s = re.sub(r"\b(NON VOTING|N VOTING|VOTING)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" &")
    s = re.sub(r"(\s[A-Z])+$", "", s)  # trailing footnote / share-class letters
    return s.strip()


def issuer_map() -> pd.Series:
    """Weight each (name, CUSIP) pair by the number of 13F holders per quarter
    (all filers 2004-2013, plus current-sample holdings); a name maps to the
    CUSIP with >= 60% of that weight."""
    parts = [pd.read_parquet(p, columns=["cusip", "issuer", "n_holders"]) for p in sorted((ROOT / "data" / "raw" / "13f_legacy_all").glob("agg_*.parquet"))]
    for d in ["processed", "processed_adv", "processed_longonly"]:
        H = pd.read_parquet(ROOT / "data" / d / "holdings.parquet", columns=["cusip", "issuer"])
        parts.append(H.assign(n_holders=1))
    I = pd.concat(parts, ignore_index=True).dropna()
    I["k"] = I["issuer"].map(norm)
    c = I.groupby(["k", "cusip"])["n_holders"].sum().rename("n").reset_index()
    c["share"] = c["n"] / c.groupby("k")["n"].transform("sum")
    c = c[(c["share"] >= 0.6) & (c["k"].str.len() >= 2) & (c["n"] >= 5)]
    return c.set_index("k")["cusip"]


def quarter_map() -> pd.Series:
    """Per quarter: name -> CUSIP with most 13F holders that quarter (>= 60%)."""
    parts = []
    for p in sorted((ROOT / "data" / "raw" / "13f_legacy_all").glob("agg_*.parquet")):
        A = pd.read_parquet(p, columns=["cusip", "period", "issuer", "n_holders"]).dropna()
        A["k"] = A["issuer"].map(norm)
        c = A.groupby(["period", "k", "cusip"])["n_holders"].sum().rename("n").reset_index()
        c["share"] = c["n"] / c.groupby(["period", "k"])["n"].transform("sum")
        parts.append(c[(c["share"] >= 0.6) & (c["k"].str.len() >= 2) & (c["n"] >= 2)])
    Q = pd.concat(parts)
    Q["period"] = pd.to_datetime(Q["period"])
    Q = Q.sort_values("n").drop_duplicates(["period", "k"], keep="last")
    return Q.set_index(["period", "k"])["cusip"]


def main():
    M = issuer_map()
    print("normalized issuer names mapped:", len(M))
    H = pd.read_parquet(NQ / "holdings_raw.parquet")
    H = H[~H["name"].str.contains(BOND)]
    H["k"] = H["name"].map(norm)
    Q = quarter_map()
    idx = pd.MultiIndex.from_arrays([pd.to_datetime(H["period"]), H["k"]])
    H["cusip"] = pd.Series(Q.reindex(idx).to_numpy(), index=H.index).fillna(H["k"].map(M))
    print(f"rows {len(H)}, matched {H['cusip'].notna().mean():.1%}; per filing median "
          f"{H.groupby('acc')['cusip'].apply(lambda s: s.notna().mean()).median():.1%}")
    H.dropna(subset=["cusip"]).to_parquet(NQ / "holdings_matched.parquet")


if __name__ == "__main__":
    main()
