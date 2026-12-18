# Institutional-trade prediction benchmark

A fixed task, fixed splits and one evaluation script, so that trade-prediction models built on public holdings
disclosures can be compared on equal terms.

## Task

For every position a fund held at the end of quarter t-1 (in that quarter's stock universe), predict what it does
by the end of quarter t: **SELL** (shares fall by more than 1%, exits included), **BUY** (rise by more than 1%) or
**HOLD**. Inputs may use only information public on the forecast date: the 45-day filing deadline after quarter t-1
for 13F, and 60 days for N-PORT. The definitions and dates are in `splits.json`.

| Population | Data dir | Train | Validation | Test |
|---|---|---|---|---|
| Form ADV hedge funds (point-in-time) | processed_adv | to 2020Q4 | 2021 | 2022Q1-2026Q2 |
| Hand-picked hedge funds | processed | to 2020Q4 | 2021 | 2022Q1-2026Q2 |
| Long-only managers | processed_longonly | to 2020Q4 | 2021 | 2022Q1-2026Q2 |
| N-PORT funds | processed_nport | 2020Q1-2021Q2 | 2021H2 | 2022Q1-2026Q2 |
| N-PORT fund families | processed_nportparent | 2020Q1-2021Q2 | 2021H2 | 2022Q1-2026Q2 |

Build the data with the scripts in `src/` (see the repository README). Every input is public and free.

## Evaluate

```
.venv/bin/python benchmark/evaluate.py --population adv --preds my_preds.parquet --out report.json
.venv/bin/python benchmark/evaluate.py --population adv --reference   # the paper's LightGBM
```

`my_preds.parquet` needs one row per test position: `fund, cusip, period, p_sell, p_hold, p_buy`.

## What is reported, and why

| Metric | Why it is there |
|---|---|
| Gain in per-fund accuracy over each fund's training majority action | Most positions repeat the fund's usual action. A gain over pooled class frequencies mixes up "this fund usually sells" with real prediction. |
| 95% CIs from bootstrapping funds and from bootstrapping managers | One manager's funds are not independent. |
| Log-loss reduction against each fund's training class frequencies | Shows whether probabilities improve, not only the argmax. |
| Within-fund-quarter AUC of buys against sells | Asks whether a model can rank stocks *within* a portfolio. Accuracy can rise from fund-level patterns alone. |
| Persistence of per-fund gains between the two test halves, with a shared baseline and with disjoint pre-test baselines | Scoring both halves against the same estimated baseline inflates persistence. In the paper it is 0.50 vs 0.28 pooled. |

## Automatic checks

`split` (no training or validation rows), `cover` (the full test set is predicted, so hard rows cannot be skipped),
`probs` (valid probabilities), and a `persist` warning when shared-baseline persistence exceeds the disjoint-baseline
estimate by more than 0.1. `test_benchmark.py` shows each check catching a deliberately broken submission, and the
reference model reproducing the paper's Form ADV gain:

```
.venv/bin/python benchmark/test_benchmark.py
```

A feature-level look-ahead audit, which scrambles every input dated at or after the cutoff and requires features to be
unchanged, is in `src/leakage_audit.py`.
