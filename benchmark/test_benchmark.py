"""Shows that the benchmark's checks catch the pitfalls they target. Run: .venv/bin/python benchmark/test_benchmark.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import evaluate, SPEC, ROOT

pop = "adv"
if not (ROOT / "data" / SPEC["populations"][pop]["dir"] / "rq1_test_preds.parquet").exists():
    sys.exit("SKIP: benchmark data are not in the repository. Build them with ./reproduce_all.sh download pipeline (see benchmark/README.md).")
P = pd.read_parquet(ROOT / "data" / SPEC["populations"][pop]["dir"] / "rq1_test_preds.parquet")
T = pd.read_parquet(ROOT / "data" / SPEC["populations"][pop]["dir"] / "features.parquet", columns=["fund", "cusip", "period", "y"])
ok = True


def expect(name, cond):
    global ok; ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'}  {name}")


ref = evaluate(pop, P)
expect("reference model passes split, cover and probs checks", all(ref["checks"][k] for k in ["split", "cover", "probs"]))
expect("reference model reproduces the paper's Form ADV gain (3.9)", round(ref["gain_over_fund_majority"], 1) == 3.9)
expect("shared-baseline persistence is flagged as inflated", not ref["checks"]["persist"])

# 1. look-ahead into validation: predictions for validation-period rows
va = T[(T.period > pd.Timestamp("2020-12-31")) & (T.period <= pd.Timestamp("2021-12-31"))].head(1000)
leak = pd.concat([P, va.assign(p_sell=1 / 3, p_hold=1 / 3, p_buy=1 / 3)])
expect("predictions dated in the validation period fail the split check", not evaluate(pop, leak)["checks"]["split"])

# 2. skipping hard cases: drop the rows the model gets wrong
skip = P[P[["p_sell", "p_hold", "p_buy"]].to_numpy().argmax(1) == P.y]
r = evaluate(pop, skip)
expect("dropping hard rows fails the coverage check", not r["checks"]["cover"])

# 3. invalid probabilities
bad = P.assign(p_buy=P.p_buy * 2)
expect("probabilities that do not sum to one fail", not evaluate(pop, bad)["checks"]["probs"])

# 4. the habit baseline: a model that always predicts each fund's training majority gains exactly 0
tr = T[T.period <= pd.Timestamp("2020-12-31")]
maj = tr.groupby("fund").y.agg(lambda s: s.value_counts().idxmax())
M = P[["fund", "cusip", "period"]].copy(); onehot = np.eye(3)[P.fund.map(maj).fillna(1).astype(int)]
M[["p_sell", "p_hold", "p_buy"]] = onehot
r = evaluate(pop, M)
expect("fund-majority model gains exactly 0 over the fund majority", abs(r["gain_over_fund_majority"]) < 1e-9)
print("for reference, habit-only model vs pooled frequencies (reported, not a check):", round(r["gain_over_pooled_majority"], 2))
sys.exit(0 if ok else 1)
