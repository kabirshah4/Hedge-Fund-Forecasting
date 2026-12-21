"""R10d: HOLD share in the test period per sample: pooled and mean/median per fund. Output experiments/hold_share.csv"""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent; rows = []
for s in ["main", "adv", "longonly", "nport", "nportparent"]:
    d = R / "data" / ("processed" if s == "main" else f"processed_{s}")
    T = pd.read_parquet(d / "features.parquet", columns=["fund", "period", "y"]); te = T[T.period > pd.Timestamp("2021-12-31")]
    h = te.groupby("fund")["y"].apply(lambda v: (v == 1).mean())
    rows.append({"sample": s, "pooled": (te.y == 1).mean() * 100, "fund_mean": h.mean() * 100, "fund_median": h.median() * 100})
pd.DataFrame(rows).to_csv(R / "experiments/hold_share.csv", index=False); print(pd.DataFrame(rows))
