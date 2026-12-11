"""Refetch 13F filings that failed during legacy_13f_all.py (e.g. SEC 504s) and
add them to the finished quarter aggregates. Units are checked against the
stored aggregate's implied price per stock (same rule as fix_units). Each
added filing is recorded so reruns never add it twice.

    python legacy_refetch.py LOG [LOG ...]
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

import edgar

LOGS, sys.argv[1:] = sys.argv[1:], []  # legacy_13f_all reads year args from argv
from legacy_13f_all import CACHE, parse, report_period  # noqa: E402

DONE = CACHE / "refetched.txt"


def failed_by_quarter(logs: list[str]) -> dict[tuple[int, int], set[str]]:
    out: dict[tuple[int, int], set[str]] = {}
    for log in logs:
        yq = None
        for line in open(log):
            m = re.match(r"(\d{4})Q(\d):", line)
            if m:
                yq = (int(m[1]), int(m[2]))
            elif line.startswith("  fail ") and yq:
                out.setdefault(yq, set()).add(line.split()[1])
    return out


def main() -> None:
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    s = edgar.session()
    stats = []
    for (y, q), paths in sorted(failed_by_quarter(LOGS).items()):
        part = CACHE / f"agg_{y}q{q}.parquet"
        todo = sorted(paths - done)
        if not part.exists() or not todo:
            continue
        A = pd.read_parquet(part)
        ref = (A["value_k"] * 1000.0 / A["shares"].where(A["shares"] > 0)).groupby(A["cusip"]).median()
        added = dropped = failed = 0
        new = []
        for path in todo:
            try:
                text = edgar.get(s, "https://www.sec.gov/Archives/" + path).text
            except Exception as e:  # noqa: BLE001
                print("  still failing", path, e, flush=True)
                failed += 1
                continue
            per, d = report_period(text), parse(text)
            done.add(path)
            if per is None or d.empty:
                continue
            d = d.groupby("cusip", as_index=False).agg(issuer=("issuer", "first"), value_k=("value_k", "sum"), shares=("shares", "sum"))
            d = d[(d["shares"] > 0) & (d["value_k"] >= 0)].copy()
            d["value_k"] = d["value_k"].astype(float)
            lr = np.log10(d["value_k"] * 1000.0 / d["shares"] / d["cusip"].map(ref)).replace([np.inf, -np.inf], np.nan).median()
            if pd.isna(lr) or 0.7 <= abs(lr) < 2.5 or abs(lr) > 3.5:
                dropped += 1
                continue
            if lr >= 2.5:
                d["value_k"] /= 1000.0
            elif lr <= -2.5:
                d["value_k"] *= 1000.0
            d["period"], d["n_holders"] = per, 1
            new.append(d)
            added += 1
        if new:
            N = pd.concat([A] + new, ignore_index=True)
            A = N.groupby(["cusip", "period"]).agg(value_k=("value_k", "sum"), shares=("shares", "sum"),
                                                    n_holders=("n_holders", "sum"), issuer=("issuer", "first")).reset_index()
            A.to_parquet(part, index=False)
        DONE.write_text("\n".join(sorted(done)))
        stats.append({"year": y, "quarter": q, "failed_before": len(todo), "added": added,
                      "dropped_units": dropped, "still_failing": failed})
        print(stats[-1], flush=True)
    if stats:
        f = CACHE / "refetch_stats.csv"
        pd.concat(([pd.read_csv(f)] if f.exists() else []) + [pd.DataFrame(stats)]).to_csv(f, index=False)


if __name__ == "__main__":
    main()
