"""Replication step 2b: split filings that cover several series into per-fund
holdings. Tables are read one at a time. A section ends at a schedule total
('Total investments', 'Net assets 100%'); each table goes to the target fund
whose name appears last between the previous section end and the table.
Tables with no such name are dropped.

Output: data/raw/nq/split/<acc>.parquet (name, shares, series)."""
import bisect
import gzip
import io
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nq_parse as P

ROOT = Path(__file__).resolve().parent.parent
NQ = ROOT / "data" / "raw" / "nq"
OUT = NQ / "split"
GENERIC = {"fund", "inc", "the", "portfolio", "series", "trust", "class", "shares", "of", "and", "&", "co", "llc", "vip", "variable", "insurance"}
HEAD = re.compile(r"(?i)(schedule of investments|\binvestments\s+(?:\(unaudited\)\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s+\d{4})")


def words(name: str) -> list[str]:
    w = re.sub(r"[^a-z0-9& ]", " ", name.lower()).split()
    return [x for x in w if x not in GENERIC]


def find_names(text: str, names: dict) -> list[tuple[int, str]]:
    hits = []
    for sid, ws in names.items():
        if not ws:
            continue
        pat = r"\b" + r"\W+(?:\w+\W+){0,2}?".join(map(re.escape, ws)) + r"\b"
        hits += [(m.start(), sid) for m in re.finditer(pat, text, re.I)]
    return sorted(hits)


END = re.compile(r"(?i)total\s+investment|net\s+assets\W{0,20}100|net\s+assets\s+\W*\s*100")


def split_doc(html: str, names: dict) -> pd.DataFrame:
    """Positions are kept identical to the raw HTML by blanking tags and
    entities with spaces of the same length."""
    blank = re.sub(r"<[^>]+>|&[#\w]+;", lambda m: " " * len(m.group()), html)
    hits = find_names(blank, names)
    ends = [m.start() for m in END.finditer(blank)]
    hp = [p for p, _ in hits]
    out = []
    for m in re.finditer(r"(?is)<table.*?</table>", html):
        st = m.start()
        j = bisect.bisect_left(ends, st)
        last_end = ends[j - 1] if j else -1
        i = bisect.bisect_left(hp, st)
        if i == 0 or hp[i - 1] <= last_end:
            continue
        sid = hits[i - 1][1]
        try:
            t = pd.read_html(io.StringIO(m.group()))
        except Exception:  # noqa: BLE001
            continue
        one = P.parse_tables(t)
        if not one.empty:
            out.append(one.assign(series=sid))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def work(args):
    acc, names = args
    o = OUT / f"{acc}.parquet"
    if o.exists():
        return
    p = NQ / "docs" / f"{acc}.htm.gz"
    if not p.exists():
        pd.DataFrame().to_parquet(o); return
    h = split_doc(gzip.decompress(p.read_bytes()).decode(errors="ignore"), names)
    h.to_parquet(o)


def main():
    OUT.mkdir(exist_ok=True)
    FL = pd.read_csv(ROOT / "data" / "fund_list_nport.csv", dtype=str)
    nm = {f.split()[0]: words(" ".join(f.split()[1:])) for f in FL["fund"]}
    F = pd.read_csv(NQ / "filings.csv", dtype=str).drop_duplicates("acc").dropna(subset=["targets"])
    F = F[F["n_series"].astype(int) > 1]
    jobs = [(r.acc, {s: nm.get(s, []) for s in r.targets.split(";")}) for r in F.itertuples()]
    with Pool(8, maxtasksperchild=20) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            if i % 200 == 0:
                print(i, "/", len(jobs), flush=True)
    print("done")


if __name__ == "__main__":
    main()
