"""Which fund sample the pipeline runs on.

Default: the hand-picked list (data/fund_list.csv -> data/processed, experiments).
Set SAMPLE=adv to run on the Form ADV list (data/fund_list_adv.csv ->
data/processed_adv, experiments_adv). Fund-independent files (universe, prices,
ticker map, implied prices, splits) are shared via symlinks.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = os.environ.get("SAMPLE", "main")
_SUFFIX = "" if SAMPLE == "main" else f"_{SAMPLE}"

# Long-history samples (SAMPLE=long, adv_long, longonly_long): holdings from
# 2004 on (pre-2013 text filings + structured data sets); their shared files
# (universe, prices, ticker map, implied prices, splits) live in
# data/processed_longhist so the main 2013-on files are never touched.
# SAMPLE=u2000, adv_u2000, longonly_u2000: same funds, 2,000-stock universe
# (shared files in data/processed_u2000shared).
LONG = SAMPLE == "long" or SAMPLE.endswith("_long")
U2000 = SAMPLE == "u2000" or SAMPLE.endswith("_u2000")
SHARED_DIR = ROOT / "data" / ("processed_longhist" if LONG else "processed_u2000shared" if U2000 else "processed")
FUND_SAMPLE = "main" if SAMPLE in ("long", "u2000") else SAMPLE.removesuffix("_long").removesuffix("_u2000")
PROC = ROOT / "data" / f"processed{_SUFFIX}"
EXP = ROOT / f"experiments{_SUFFIX}"
FUND_LIST = ROOT / "data" / ("fund_list.csv" if FUND_SAMPLE == "main" else f"fund_list_{FUND_SAMPLE}.csv")
IS_MAIN = SAMPLE == "main"
# Train / validation split. N-PORT starts in late 2019, so those samples train
# on 2020Q1-2021Q2 and validate on 2021H2; the test period (2022 on) is the same.
_SPLITS = {"nport": ("2021-06-30", "2021-12-31"), "nportparent": ("2021-06-30", "2021-12-31")}
TRAIN_END, VAL_END = _SPLITS.get(SAMPLE, ("2020-12-31", "2021-12-31"))
SHARED = ["universe.parquet", "implied_prices.parquet", "cusip_map.parquet",
          "prices_daily.parquet", "splits.parquet"]

if not IS_MAIN:
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)
    EXP.mkdir(parents=True, exist_ok=True)
    for f in SHARED:
        link = PROC / f
        if not link.exists() and not link.is_symlink():
            link.symlink_to(SHARED_DIR / f)
