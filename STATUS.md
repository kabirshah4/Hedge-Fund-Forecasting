# Work status (updated 2026-12-10)

Backup of everything costly to recreate: `~/Research-Backups/hedge-fund-paper/latest`
(run `tools/backup/backup.sh` any time; it is incremental). To restore after a loss,
copy `data/`, `experiments*/`, `paper/` back from there; raw downloads
(`data/raw/13f`, `nport`, `news`) can be re-downloaded.

## Done (in the paper, PDFs 8 pages, anonymity checked)
- Full rebuild from raw data (13F, Form ADV, long-only, N-PORT funds and families).
- Firm characteristics rebuilt from SEC XBRL (`data/processed/firm_chars.parquet`).
- Missing prices: filled from 13F implied prices (`rq3_v2.py`, 94-96% recovered).
- Survivorship: Form ADV list keeps 35 funds that later stopped filing (macros `\advdead`).
- Validation-year sensitivity (`val_sensitivity.py`).
- Equivalence bounds, planted rules, label robustness, new-position model, gap figure.

## Running / next
1. `src/chrono_news.py`: ChronoBERT (2020 cut-off) news embeddings; no memorization possible.
   Cache: `data/processed/chrono_news_emb.parquet`. Result: `experiments/rq2_chrono_news.csv`.
2. `src/legacy_13f_all.py`: all filers' 13F 2004-2013 for a point-in-time universe.
   (09:35 restart: fixed int-dtype crash in fix_units that had looped on 2004Q1 for ~50 min.)
   Resumable per quarter: `data/raw/13f_legacy_all/agg_YYYYqQ.parquet`.
3. Done already: our funds' pre-2013 holdings, `data/processed*/holdings_legacy.parquet`
   (parser `src/legacy_13f.py`; validated vs structured data, 96% recall, exact shares).
4. After 2: prices back to 2004, universe, labels, features for 2004-2026; rolling
   out-of-sample tests; RQ3 with ~70 quarters; update paper; rerun blind reviews.

## Plan to answer the external critique (pasted by user 2026-12-10)
- RQ3 power: rerun surprise-trade returns on 2008-2026 rolling predictions (~70 quarters).
- 71% gap: (a) pre-2013 years via long history; (b) small stocks: rerun with a 2,000-stock
  universe (build_universe SIZE); (c) Morningstar: not possible, N-PORT is the stand-in.
- Novelty: pre-registered fund-skill test (docs/decisions.md): does trade unpredictability
  predict next-year holdings-based returns? Scripts: rolling_long.py, fund_skill.py
  (smoke test on 2016-2024 only: slope +0.97, t 0.6, 423 fund-years; not the real test).
- Long-history plumbing ready: SAMPLE=long|adv_long|longonly_long (sample.py), prep_longhist.py,
  get_market_data.py with PRICE_START/END/SUFFIX (pre-2013 prices downloading).

## Needs the user
- Before submission: update the anonymous mirror (anonymous.4open.science/r/hedge-fund-13f) to the latest commit;
  it still serves commit 1971db8 (safe, but missing today's scripts). Re-verify no name/path leaks.
- `EDGAR_IDENTITY` is set in `~/.zshrc`.
- LLM news (Llama via Ollama) not rerun; ChronoBERT replaces it as the clean test.
- Nothing is committed.

## Check (hourly)
- Backup ok (1.9G). Jobs alive: legacy_13f_all (4 quarters done, now 2005), ChronoBERT (1.02M/1.39M), u2000 map_tickers.
- Paper: rounds 1-4 blind review all 3/5; latest fixes in 32ec12b (power statement error fixed, LightGBM vs lookup +1.5 [0.2,2.9]).
- Next paper step: cut RQ3 to one paragraph; FM classifier head.
- RQ3 cut to 3 short paragraphs (uncommitted, 8 pages OK).
- Running src/fm_probe.py: classifier head (logistic, cross-entropy) on frozen Chronos-2 embeddings, with/without fund identity -> experiments/rq2_fm_probe.csv.
- DONE 2,000-stock RQ1 (experiments_*u2000): gain hand-picked +4.8 [2.2,7.7], ADV +5.3 [2.9,8.2], long-only +6.8 [3.8,10.0] vs top-500 +4.1/+3.5/+6.3. Small stocks do not lower predictability. Not yet in paper.
- Paper working tree restored to 1075f2f (user request); later fixes in a66e67f..32ec12b; uncommitted RQ3 cut saved in scratchpad/pre_revert_uncommitted.diff.
- FM classifier head done (experiments/rq2_fm_probe.csv): best fine-tuned+fund id +2.5 [0.5,4.9]; zero-shot emb only +2.0 [-0.2,4.3]; below LightGBM +4.1. Added to RQ2.
- Re-applied factual fixes on restored 1075f2f text (robustness range, 71% softened, power units, small-stock wording) + 2,000-stock sentence. Uncommitted.
- Rebuilt: 8 pages both, anonymity 0. Classifier head + 2,000-stock in paper (uncommitted).
- 2026-12-10 13:04 ChronoBERT eval fixed (segfault = OpenMP threads; run with OMP_NUM_THREADS=1). +0.0 [-0.6,0.8] prev, -0.2 [-0.8,0.3] now. In RQ2 (macros cbprev/cbnow). 8 pages, anonymity 0. Uncommitted.
