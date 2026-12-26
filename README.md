# Habit, Mechanics, and Selection

Code for the paper *Habit, Mechanics, and Selection: What Predicts Institutional Trades in 13F Filings*.

It asks three questions:
- **RQ1:** How predictable are hedge funds' quarterly buy/hold/sell decisions from public information?
- **RQ2:** Do time-series foundation models (Chronos-2, TimesFM, a finance-pretrained Chronos) or news (FinBERT, an LLM) help?
- **RQ3:** Do the trades no model predicts earn more?

All inputs are free and public: SEC Form 13F and Form ADV data, OpenFIGI, Yahoo Finance, FNSPID news, the EPU index and Fama–French factors.

## Folder layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX source; `main.pdf` (named), `anonymous.pdf` (review copy), `appendix.pdf` (online appendix). All numbers come from `paper/numbers.tex`, written by `src/make_numbers.py`. |
| `src/` | Pipeline and experiment scripts (run from `src/`). |
| `experiments/` | Result tables for the main hand-picked sample. |
| `experiments_<sample>/` | The same for other samples: `adv`, `longonly`, `nport`, `nportparent`, `*_long` (2004+ history), `*_u2000` (2,000-stock universe), `nq*_long` (public rebuild of the mutual-fund setting). |
| `data/` | Fund lists (tracked); raw and processed data (not tracked, re-downloadable). |
| `docs/` | Decisions log, backlog, SSRN package (`docs/ssrn/`). |
| `STATUS.md` | Dated work log. |

## Reproducing (what works from a fresh clone)

Checked on a fresh clone (2026-12-26):

| Step | Command | Needs |
|---|---|---|
| Install | `uv venv -p 3.12 && uv pip install -e .` | nothing |
| Paper numbers from saved results | `cd src && ../.venv/bin/python make_numbers.py` | nothing: about 2,170 of the 2,422 generated numbers are rebuilt from the tracked `experiments*/` tables; the rest come from processed data, and the script prints which it kept |
| Tests and benchmark | `python tests/run_tests.py`, `cd benchmark && python test_benchmark.py` | processed data (otherwise they print SKIP) |
| Everything from raw SEC data | `./reproduce_all.sh` | `EDGAR_IDENTITY`, hand-downloaded files below, days of runtime |

Processed data are not tracked because they are large and rebuilt deterministically from public filings.

## Setup

Requires Python 3.12. Install with `uv`:

```bash
uv venv && uv pip install -e .
export EDGAR_IDENTITY="Your Name your.email@example.com"   # SEC requires a contact in the User-Agent
```

If the project path contains a `:`, `uv run` fails. Call `.venv/bin/python` directly, as in the commands below. Run every script from `src/`.

## Data you download by hand

Put these files in `data/raw/`:

| Folder | Source |
|---|---|
| `13f/` | Downloaded by `download_13f.py` (SEC Form 13F data sets, 2013Q3 onward) |
| `adv/` | SEC Form ADV filing data 2011–2024, parts 1 and 2. Unzip into `adv/extracted/`. |
| `news/` | FNSPID: `All_external.csv` and `nasdaq_exteral_data.csv` (github.com/Zdong104/FNSPID_Financial_News_Dataset) |
| `epu/` | `US_Policy_Uncertainty_Data.xlsx` (policyuncertainty.com) |
| `ff/` | Fama–French 5 factors (2x3) and momentum, monthly CSVs (Ken French data library) |

## Pipeline (main, hand-picked sample)

| Step | Script | Output |
|---|---|---|
| 1 | `download_13f.py --go` | 13F data sets |
| 2 | `find_fund_ciks.py` → check by hand → `data/fund_list.csv` | fund list |
| 3 | `build_holdings.py` | holdings, 13F-implied prices |
| 4 | `build_universe.py` | top-500 stock universe per quarter |
| 5 | `map_tickers.py`, `map_tickers_fallback.py`, `get_market_data.py` | CUSIP→ticker, prices, splits |
| 6 | `build_labels.py`, `build_features.py` | BUY/HOLD/SELL labels, features |
| 7 | `baselines.py`, `rq1_bootstrap.py`, `rq1_metrics.py`, `robustness.py`, `fig_rq1.py` | RQ1 |
| 8 | `prepare_news.py`, `score_news.py` (FinBERT) | news sentiment |
| 9 | `run_chronos.py`, `chronos_scores_all.py`, `run_tsfm_extra.py` | foundation-model forecasts |
| 10 | `llm_news.py --export`, `tools/llm_runner/run_jobs.py`, `llm_news.py --import …` | LLM reading of news |
| 11 | `rq2_models.py`, `llm_memorization.py` | RQ2 |
| 12 | `rq3_returns.py`, `rq3_factors.py`, `rq3_by_style.py` | RQ3 |
| 13 | `leakage_audit.py` | future-scramble test |

## Later checks (each script's docstring gives its usage)

| Script | Question |
|---|---|
| `ladder.py`, `ladder_nested.py`, `seed_ladder.py`, `lstm_ladder.py` | what past actions, mechanics and other features each add |
| `persistence_cross.py`, `persistence_diff.py` | persistence when test halves share a model, a baseline, both or nothing |
| `audit_checks.py`, `baseline_ties.py` | hedge-fund share, corporate events, revisable inputs, near-tied baselines |
| `audit_holes.py`, `pooled_ladder.py` | reliance on single funds; funds vs. trades weighted equally |
| `locked_test.py` | saved models for the pre-specified 2026Q4 test (`docs/prereg_2026Q4.md`) |

Yahoo prices are not redistributed; `docs/data_checksums.txt` identifies the copies used. `python tests/check_pdfs.py` checks the built PDFs for missing tables, figures or references.

## Rule-based sample (SEC Form ADV)

```bash
.venv/bin/python build_fund_list_adv.py      # data/fund_list_adv.csv
export SAMPLE=adv                             # scripts now use data/processed_adv, experiments_adv
for s in build_holdings build_labels build_features baselines rq1_bootstrap rq1_metrics robustness rq3_returns rq3_factors; do
  ../.venv/bin/python $s.py
done
```

Files that don't depend on the funds (universe, prices, ticker map) are shared between the two samples.

## Layout

- `src/`: pipeline scripts. Each starts with a docstring explaining what it does and why.
- `experiments/` and `experiments_adv/`: result tables (CSV) and figures.
- `paper/`: LaTeX source (ACM `acmart`). Builds with `tectonic main.tex` or on Overleaf.
- `docs/`: research plan, decision log (`decisions.md`) and step-by-step notes (`process/`).
- `tools/llm_runner/`: a standalone LLM job runner. It needs only Ollama and the system `python3`.

## AI use

The analysis code and much of the text were written with Claude (Anthropic) via Claude Code, under the author's direction. See the AI disclosure in the paper.
