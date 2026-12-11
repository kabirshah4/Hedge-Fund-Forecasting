# MORNING SUMMARY (updated Dec 11 11:15, after commit 8248f46)
- Running: Cohen replication download (src/nq_download.py, 7/145 trusts, ETA ~8-9 pm); Chronos-2 classifier lr sweep (fm_e2e.py, hours).
- Done since commit (uncommitted): dollar-weighted gain (ADV +3.8 [1.3,7.2]), LSV herding (same sign), LSTM sweep (61.2%, all 60.0-61.5%), 13F blind-spot sentence. All in paper, 8pp.
- Next: N-Q parser + name->CUSIP matching while download runs; then their protocol. Regrades only on user request.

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
- 2026-12-10 13:34 hourly: download running (current quarter above), backup ok. Waiting.
- 2026-12-10 14:04 Started 2nd downloader 2010-2013 (legacy_late_loop.sh, log rebuild/legacy_late.log); edgar.get now retries 502/504. Earlier 504 failures were skipped, not retried (~95 filings).
- 2026-12-10 14:05 Refetched skipped 504 filings into quarter aggregates (src/legacy_refetch.py; stats data/.../refetch_stats.csv). Rerun at end of download: python legacy_refetch.py rebuild/legacy_all*.log rebuild/legacy_late.log (idempotent).
- 2026-12-10 14:34 Stopped 2nd downloader: SEC 504/timeouts ~30% under 2 processes. Main downloader at 2007Q4. Refetch skipped filings at end with legacy_refetch.py.
- 2026-12-10 15:34 hourly: download at 2008Q4 (~13 min/quarter), ETA download ~19:45. Backup ok.
- 2026-12-10 16:34 hourly: download 2009Q3, running. Backup ok.
- 2026-12-10 17:16 Rank split (src/rank_split.py, experiments/rank_split.csv): gain 1-500 vs 501-2000: hand-picked +4.9 [2.6,7.7] vs +6.2 [2.9,9.9]; ADV +4.1 [2.2,6.4] vs +5.8 [2.9,8.9]; long-only +7.2 [4.1,10.4] vs +6.2 [3.0,9.6]. Long-history dry run on partial data: pipeline script scratchpad/long_pipe.sh (MAP_DIR/UNIV_DIR=processed_longhist, UNIV_START=2004). Bug found: without those env vars, map_tickers/build_universe rewrite data/processed (verified identical to backup, no damage).
- 2026-12-10 17:27 Sakana review (5 agents, strict NeurIPS form): all 4/10 Reject. Fixes: 71% para now says pipeline recovers planted rules + rank split; discussion trimmed; fund-families aside cut. fm_e2e.py (end-to-end Chronos-2 classifier + MLP head) training. 8 pages.
- 2026-12-10 17:32 Oracle text clarified (two oracle models defined; abstract/intro say LightGBM given direction as feature). paperreview.ai: Accept. 8 pages.
- 2026-12-10 17:36 who_gains.py: no trait robustly explains per-fund gain; median 0 because model repeats majority for 24/49 (ADV 40/69); where it departs gain +8.1 [4.2,12.6] (ADV +8.2, LO +8.5). In paper. 8 pages.
- 2026-12-10 17:36 hourly: backup ok (2.7G); download 2010Q2; e2e classifier training (MLP head +2.8 [0.6,5.4]); long dry run in map_tickers.
- 2026-12-10 17:41 Plan (6 months to ICAIF '27): no email to Cohen et al. (user decision). Next after pre-2013: fund-level mutual-fund holdings from SEC N-Q/N-CSR 2004-2019 to rebuild the 71% setting; then restructure around direction vs selection.
- 2026-12-10 17:44 Decision rule: N-Q/N-CSR rebuild only if long history raises accuracy noticeably (S2); if null (S1), shrink 71% section to one paragraph and restructure instead. Decide with user after long-history results.
- 2026-12-10 17:58 decompose.py (experiments/decompose*.csv): per-fund habit/public/direction/selection = hand-picked 56.6/4.1/2.8/36.5; ADV 59.3/3.5/3.8/33.4; LO 49.7/6.3/4.2/39.8. Candidate lead figure for restructure. Not in paper yet.
- 2026-12-10 18:05 fm_e2e first run (class-weighted CE, 3 epochs): end-to-end -17.4 [-24.8,-10.1], val acc still rising; flawed setup (weights optimize balanced acc). Kept as experiments/rq2_fm_e2e_weighted_3ep.csv. Rerun unweighted, 5 epochs.
- 2026-12-10 18:10 fig_decompose.pdf made (src/fig_decompose.py). Restructure plan drafted: docs/restructure_plan.md (apply after long-history results).
- 2026-12-10 18:15 Pre-registration check: added missing size-momentum adjusted tercile secondary to fund_skill.py and fund_skill_holm.py (Holm across 3 samples). Smoke test unchanged (slope +0.97, t 0.6). Full post-download chain: scratchpad/long_all.sh.
- 2026-12-10 18:22 rq3_v2.py: RQ3_LONG=1 mode (processed_longhist shared, rolling_preds, *_long samples, out experiments/rq3_long.csv); default run unchanged. Added to long_all.sh.
- 2026-12-10 18:34 hourly: backup ok; download 2011Q1; e2e rerun epoch 4/5 (val ~61%); long dry run still mapping tickers.
- 2026-12-10 18:44 Dry run found bug: build_labels FIRST_PERIOD hardcoded 2013-06-30 -> long samples had no pre-2013 labels. Fixed (2004-03-31 if SMP.LONG). Rerunning dry run (rebuild/long_dry2.log).
- 2026-12-10 18:47 MUST-FIX before submission: within-fund-quarter buy-vs-sell AUC (src/within_auc.py, experiments/within_auc.csv) = 0.60 [0.56,0.64] hand-picked, 0.59 ADV, 0.64 LO (pooled 0.65-0.67). 'Stock selection is not predictable' overclaims: rewrite as 'weakly predictable as a ranking, rarely flips predictions' in restructure. Also softened 'any model' -> 'models like ours'. Sakana-ICAIF: 5x 4/10.
- 2026-12-10 18:49 Long dry run 2 OK: test years 2008-2010 now use pre-2013 history (2011-13 missing until download ends). Dry-run fund-skill numbers are on partial data and NOT a result; real pre-registered run only on complete data via long_all.sh.
- 2026-12-10 18:50 Watcher started (rebuild/long_all.log): waits for download loop to exit, checks >=37 quarters + final line, then runs long_all.sh. Note for restructure: reviewer worry 'multi-book aggregation lowers predictability' not supported: gain vs median holdings rho +0.20 [-0.13,0.50] hand-picked, +0.30 [0.06,0.51] ADV (bigger firms gain more), +0.04 LO (experiments/who_gains.csv).
- 2026-12-10 18:52 End-to-end Chronos-2 classifier (unweighted, 5 epochs): +3.8 [1.5,6.5], MLP head +2.8 [0.6,5.4]; matches LightGBM (+4.1), no more. In RQ2 text (macros eetwoe). 8 pages. User: keep the foundation-model section in the restructure.
- 2026-12-10 18:53 Abstract/intro/discussion now lead RQ2 with end-to-end classifier (matches LightGBM, no more); 'forecaster mismatch' framing removed. 8 pages.

## 2026-12-10 19:15 handoff
- Blind regrade: ours ~3.17 (sound 4, clarity 2.7, novelty 2.7). 5 real ICAIF'26 accepts avg 3.37 (clarity 3.8). Priority = clarity restructure (docs/restructure_plan.md), then novelty via long history.
- Long-history chain runs unattended: download ~20:55 -> watcher runs long_all.sh (log scratchpad/rebuild/long_all.log) ~22:30. Next: read experiments_long*/ + fund_skill_holm.csv + rq3_long.csv, report S1/S2/S3, update paper.
- Reviewer asks (cheap): label-threshold sensitivity, flow-adjusted labels.
- USER WISH (overnight run, after restructure): look for a genuine new finding to raise novelty. Rules: no p-hacking; write the hypothesis in STATUS.md BEFORE running; report every test tried (nulls too); label as exploratory unless pre-registered. Candidates: (1) does predictability change pre/post 2013 with long history; (2) do funds whose trades turn LESS predictable earn more later (skill signal, needs Holm); (3) crowding: is the predictable part shared across funds in the same quarter.
- 20:34: download slowed to ~1 quarter/hour (31/37 aggs). ETA download ~02:30, chain ~04:00. If 22:47 run sees download still alive: do NOT restart anything; do restructure only; results run at 04:47.

## Detailed external review (pasted 2026-12-10 night) — FIX LIST for overnight runs (verify each against source first)
Text fixes:
- Intro RQ1 answer: "no harder to predict" -> qualify (long-only edge could reach 5.6).
- "only free SEC data" -> "free SEC filings and public market data" (abstract + contrib 1).
- RQ1 scope: say ex-ante forecast from t-1 info; nowcasts only for news in RQ2.
- Contrib 4 "labels net of flows" -> "net of fund-wide scaling".
- Oracle: make feature consistent (binary direction vs continuous buy share — check code); reframe "Direction is predictable, stock selection is not" -> habit drives gains; even with oracle direction, selection weakly predictable (use within-AUC ~0.60). Note LGB+oracle gains are additive.
- TOST bounds: state they use main rows (30q vs 6q); also report matched 6q-window bounds.
- Planted rules: qualify as shared cross-fund signal (or add per-fund random-sign rule test).
- FM forecasters: note global 2021 cut-offs vs per-fund base rates; state decile->P(up)-P(down) interpolation.
- Methods: add Chronos-2 classifier (linear probe + e2e: inputs incl. fund embedding, loss, epochs, val), ChronoBERT pipeline, Llama/FNSPID coverage 2022-23 + missing encoding.
- Per-fund protocol: was min leaf 200 kept? If so rerun with smaller min_child_samples.
- N-PORT: document fiscal-quarter alignment + 60-day lag; justify N-PORT absent from RQ3.
- RQ3: stock-level spread return window; unsigned sort (consider signed net-surprise sort); list the 24 calendar-time regressions, weighting, entry timing, horizon for power numbers; NW lags.
- Report or point to repo: 15 firm chars ablation, yearly retraining, firm types, dollar weights, equal-weight per fund, long-only w/o ETF sponsors; define "Large trades only (±25%)" and "only 12 training quarters"; note "+earlier period" changes two factors.
- Yahoo vs 13F-implied price cross-check for ticker reuse; report train-period price coverage.
Typos: Table1 AUC dash for +covariates row (0.577); comma splice line ~450 (LSTM also gives probs); "as it is" -> "nor is it" (~502); clarify rank-split subsets exceed overall gain; refs [6],[10],[11] missing spaces (bib).
- Same review, labeled version: MAJORS = RQ1 answer qualifier, N-PORT alignment/60-day lag, per-fund min-leaf 200, calendar-time regressions spec, planted-rule shared signal, matched-window TOST, oracle framing, Table 5 cross-fund confounding (ADD within-fund-and-quarter spread to paper; already in repo?), N-PORT absent from RQ3, Chronos-2 classifier specs, ChronoBERT/FNSPID specs. Also: define "net of fund-wide scaling" rule in Sec 4.
- 21:10 FIXED now: RQ1 qualifier, data-source wording (abstract+intro), net of fund-wide scaling, oracle framing -> 'Habit, not stock selection, drives predictability' (oracle = continuous buy share, verified in decompose.py), comma splice, 'nor is it', per-fund settings documented (code uses 15 leaves/min 20/200 rounds, no early stop -> reviewer worry unfounded). Bib spacing = pdftotext artifact. REMAINING: matched-window TOST, planted per-fund rule, Table5 within-fund spread, methods specs (Chronos clf, ChronoBERT, FNSPID coverage, N-PORT alignment, cal-time regs), repo-pointer robustness list, Table1 AUC dash.
- 21:40 BUG: 2011Q4 crashed every pass (ZeroDivisionError in fix_units, object dtype px/px_med=0) -> loop re-ran it since 19:43. Patched legacy_13f_all.py (numeric cast, px_med<=0 -> NaN). Loop picks it up on next pass. New ETA: download ~+5-6 quarters after 2011Q4 completes (~03:00-04:00), chain after.
- 22:00 done: methods now specify Chronos-2 logistic/end-to-end classifiers + ChronoBERT; trimmed intro filler ('close the obvious loopholes'), discussion opener, size passage to stay 8 pages. Table 1 AUC dash is correct (row D = returns+EPU, AUC not computed; 0.577 is returns-only config). STILL TODO: matched 6q TOST, per-fund random-sign planted rule, Table 5 within-fund-quarter spread, FNSPID 2022-23 coverage, N-PORT alignment/60-day lag, 24 cal-time regs spec, scaling-rule definition, repo pointers. Note: page budget is full — each addition needs an equal cut.
- 23:40 2nd 2011Q4 crash: OverflowError writing parquet (absurd parsed int). Patched fix_units: shares/value_k -> float, drop >=1e13. Tested. Loop picks up next pass (~1h/pass). ETA download ~05:00-06:00, chain +1.5h.
- 00:45 2011Q4+2012Q1 done (33 aggs). 2012Q2: SEC full-index files (form/master/company/crawler.idx) are served EMPTY -> '0 filings' crash loop. Patched index_rows to rebuild from daily-index form.*.idx when full-index lacks 13F-HR (tested: 3,326 filings). Remaining 2012Q2-2013Q2 (5 quarters). ETA download ~05:30, chain ~07:00.
- 02:25 DOWNLOAD COMPLETE (38 quarters, 882,639 stock-quarters). Watcher started long_all.sh (refetch running). ETA results ~04:00-05:00.
## 02:50 LONG-HISTORY RESULTS (chain finished 02:46, no errors)
- Hand-picked, rolling yearly retrain with history from 2004: gain over per-fund majority 2008-2026 = +4.1,+3.6,-0.2,+5.2,+2.6,+2.5,+1.6,+0.7,+2.9,+1.8,+2.6,+1.3,+2.5,+4.0,+3.6,+3.9,+7.2,+5.8,+4.3. Accuracy 56-63% every year. Test years 2022-26 ~+4.9 (main pipeline +4.1). Pre-2013 not more predictable.
- Form ADV long: +0.6..+5.9 (2013-26). Long-only long: +2.7..+11.6.
- PRE-REGISTERED fund skill (unpredictability -> next-year adj return), Holm: hand-picked slope 1.13 t 1.18 p .24 (Holm .71); ADV .54 p .48 (.97); long-only .32 p .52 (.97). NULL.
- RQ3 long: no robust spreads (see experiments/rq3_long.csv).
- VERDICT: S1 (null). Longer history does NOT close the gap to 71%; decision rule -> no N-Q/N-CSR rebuild; shrink 71% section, restructure. Paper: add one sentence + by-year evidence ("history from 2004 leaves accuracy 56-63% in every year") and the pre-registered skill null with Holm.
- 03:10 PAPER UPDATED with long history: discussion + intro (history to 2004 doesn't close gap; acc 56-63% every year from 2008), conclusion, RQ3 pre-registered fund-skill null (p .24, Holm >= .71). Macros via make_numbers long_history(). Cut size/holdings sentence for space. 8 pages both, 0 undefined, anonymity 0.
- 03:45 matched-window TOST done (normal approx from short_training CIs; experiments/equivalence_matched.csv): margins 2.9 hand-picked, 2.4 ADV (tighter than 3.7/2.6). In paper via qmatchM/A. 8pp ok.
- 04:45 Table5 cross-fund confound: within-fund-quarter spreads (rq3_v2.csv, 6 tests) all n.s. (min p .10); added to RQ3 text via \wsminp. 8pp ok. NEXT: per-fund random-sign planted rule; N-PORT alignment/60-day lag text; cal-time regression spec; scaling-rule def; FNSPID coverage.
## 04:55 New-finding hypotheses (written before testing at 21:xx; exploratory)
- H1 pre-2013 more predictable? Hand-picked funds present in both periods (34): pre minus post gain -1.3 [-3.9, 1.2], p .30 -> NULL (if anything less). ADV/long-only long samples have no pre-2013 fund-years (selection starts 2013) -> untestable. experiments/pre_post_2013.csv
- H2 less predictable funds earn more next year: pre-registered fund-skill test -> NULL (Holm p >= .71).
- H3 crowding: NOT yet tested (needs design; next run).
- Honest read: no new positive finding so far. Novelty lever = clean nulls + decomposition figure, not a new effect.
- 05:20 added N-PORT quarter-end alignment + RQ3 exclusion reason (data.tex), scaling-rule definition (results). Label-threshold (HOLD ±5%, ±25%) and scaling tests already in Table 3. Launching blind regrade.
- 05:35 Blind regrade after fixes: 3.5/3.0/3.0 = 3.17 (unchanged). Clarity 2.5/2.5/3.0, Soundness 4/4/4, Novelty 3/2.5/2.5. Fixes didn't move clarity -> the real restructure (decomposition figure lead, fewer inline numbers) is required. Reviewer asks: show 2004+ accuracy series + scramble test in paper (not repo); gain excl. 11 no-dominant-action funds; style split for multi-strategy/quant firms; flow/AUM proxy.
- 06:40 Reviewer Q 'gain excl. 11 no-dominant funds': +1.5 [0.2,3.1] hand-picked (ADV +1.3 [0.4,2.4]) -> gain not only from those funds; now with CI in paper. NOTE long-only rest = -1.3 [-2.5,-0.3] (their whole gain is low-majority funds) - not in paper yet, consider. NEXT: 2004+ accuracy mini-figure, restructure.
- 07:45 RESTRUCTURE step 1: decomposition figure (fig:decomp) now Figure 1, leads RQ1 with one-sentence story (habit 57%, public +4, direction +3, 36% wrong = selection). Oracle subsection merged into it; LSTM/simple-rules text and CI wording compressed; per-fund figure shrunk to 0.62 width (check legibility). 8pp both, 0 undefined, anon 0. NEXT: 2004+ accuracy mini-figure (reviewers asked), then regrade.
- 08:40 Gap figure (fig:gap) now has 2 long-history rows (mean per fund, from experiments_long/rolling_fund_year.csv): history from 2004, test 2022-26: +4.9 (61.9%); pre-2013 test 2008-12: +2.8 (58.9%). Shows history null on the page. 8pp, 0 undefined, anon 0.
- 09:10 Regrade after decomposition fig + history rows: 3.0/3.5/3.5 = 3.33 (up from 3.17). Clarity 2.5/3/3 (up from 2.5/2.5/3). FIX NEXT: Data section must describe pre-2013 13F text-filing pipeline (reviewer flagged gap); justify LightGBM over LSTM in one clause; RQ3 minimum detectable spread stated plainly; style split (multi-strategy/quant) asked by 2 reviewers.
- 10:00 Fixes: pre-2013 data described (data.tex); LSTM/LightGBM clause; oracle wording unified (rule = binary direction, LightGBM = continuous buy share) in abstract/intro/method; Sec 6 'long-run habitual direction'; labeled parentheticals; p-values consistent leading zeros (make_numbers lstrip removed); dropped mentions of unreported checks (equal-weight diag, yearly/firm types/dollar list). 8pp both, 0 undefined, anon 0. LEFT: style split; ETF-sponsor exclusion; per-fund planted rule; FNSPID coverage; cal-time spec.
- 10:20 Style split now in paper: multi-strategy +7.9, quant +4.3 (6 funds each) vs L/S +1.7 -> firm-level aggregation does not hide predictability. Trimmed macro-F1 clause + redundant related-work method sentence. 8pp, 0 undefined, anon 0. Next: final regrade.
- 10:35 FINAL regrade: 3.5/3.5/3.5 = 3.5 (from 3.17 last night). Clarity 2.5/3/3, Novelty 3/3/3, Soundness 4/4/4. Above 5-accept avg (3.37). Remaining asks: contact/replicate CLN labels, class-mix-free primary metric, fund-identity-only lookup share (lookup baseline exists), ETF-sponsor exclusion.
- (cont.) ETF-sponsor exclusion now in data.tex (long-only +6.8 without vs +6.3 with). News coverage 2022-23 = 61% of test positions with a headline in quarter t (experiments/news_coverage.csv) -> in RQ2 text. 8pp ok.
- (cont.) NEW src/hetero_injection.py: fund-specific opposite-sign momentum rules (cancel when pooled), 25% funds, 3 draws: recovered 91% (20% of positions), 99.9% (all). In paper planted-rule list. Answers 'shared-rule' review point. 8pp ok.

- 07:36: Calendar-time regressions now specified in method.tex (about 51 monthly returns, Newey-West lags = holding months, 3 spreads x 2 weightings x 4 holding windows = 24 tests); power sentence says it uses 3-month alphas. Both PDFs 8 pages, 0 undefined, anonymity OK. Not committed.
- 07:37: Hourly check: backup ok; download long finished. Fund-identity share item: already covered by decomposition figure (habit term \dhab) and RQ1 feature sentence; closed. Next: class-mix-free metric.
- 08:13: Morning-run prompt re-fired; all its steps already done (chain, hypotheses, threshold tests, restructure, regrade 3.5). Open: flow-adjusted labels (needs AUM proxy), class-mix-free metric.
- 08:30: Class-mix-free metric: per-fund balanced accuracy (src/balanced_acc.py -> experiments/balanced_acc.csv). LightGBM 36.8% vs 33.3% majority, gain +3.5 [2.2, 4.8]; ADV +4.0, long-only +6.6. Added to method.tex Metrics; LSTM sentence compressed. 8pp both, 0 undefined, anon 0. Not committed.
- 08:34: H3 DESIGN (written before running, exploratory, one test): for each test position, herding = |buy share - 0.5| among OTHER sample funds trading that stock that quarter (>=2 others; leave-one-fund-out; descriptive split, not a feature). Hypothesis: LightGBM gain over majority (per-fund mean, hand-picked) is larger in top-tercile herding positions than bottom tercile. Statistic: top-minus-bottom gain, fund-bootstrap 95% CI, 2000 draws. Report whatever comes out; ADV/long-only as replication.
- 08:34: H3 RESULT (src/crowding.py -> experiments/crowding.csv): OPPOSITE of hypothesis. Gain high-herding minus low-herding: hand-picked -2.1 [-3.8, -0.5]; ADV -2.9 [-5.6, -0.8] (replicates); long-only -0.2 [-1.7, 1.2]. Model helps on fund-specific trades, not crowded ones. Exploratory (one pre-registered test, sign reversed). Not yet in paper. Not committed.
- 08:42: Citations checked (36): 25 classic OK; 10 arXiv verified on arxiv.org; Cohen NBER w34849 + SEC PF stats Q1 2025 verified; Zhong #250 + AlphaLeak #399 ICAIF26 read in full (docs/decisions.md) but not indexed online yet -> add DOI later. Proofread subagent: fixed LSTM wrong number, abstract planted-rule claim, ETF sentence, LLM names gap, sells sign, ChronoBERT cite order, regression spec wording, discussion ending, captions. Crowding (H3, exploratory, reversed sign) added to RQ1. Fig 2 regenerated (>=7pt print, titles above, darker dots). ICAIF27 CFP not posted yet (ICAIF26: deadline Aug 2/9, 2026). 8pp both, 0 undefined, anon 0. COMMITTED at user request.
- 08:54: Remaining proofread items fixed (abbreviations AUC/LSTM/CIK/MLP defined, five-samples list, comma style, decomposition sentence, four-cases ref). DOIs for Zhong/AlphaLeak: TODO when ACM publishes. Launched 3 blind reviewers + second proofread. 8pp both, 0 undefined, anon 0. Uncommitted since 73e0af4.
- 08:56: Blind regrade 3.0/3.0/3.0 (down from 3.5; this run prompted "calibrated and critical, not generous"). Clarity 2.5/3/2.5, Novelty 2.5x3, Soundness 3.5x3. Shared asks: 71% gap unexplained, abstract number overload, "pre-registered" unverifiable, Table 1 bold vs text, firm-level aggregation central. 2nd proofread: fixed broken AUC table ref, crowding order/wording, RQ2 takeaway, Morningstar/pre-2013 contradiction. Uncommitted.
- 08:59: Abstract cut to ~5 numbers; Table 1 caption explains keeping LightGBM; pre-registered -> specified before testing. 8pp, 0 undefined, anon 0. Committed.
- 08:59: AGGREGATION TEST DESIGN (before running): hand-picked funds, per-fund LightGBM gain over majority regressed on multi-book dummy (multi-strategy or quant) + log mean positions per test quarter + fund majority-baseline accuracy. Hypothesis from reviewers: if firm-level aggregation hides predictability, multi-book firms should be LESS predictable (negative dummy). Report dummy coef with fund-bootstrap 95% CI (2000 draws). One test.
- 09:00: AGGREGATION RESULT (src/aggregation.py): multi-book (multi-strategy+quant, 12 funds) vs single-book, controls log positions + baseline: +4.5 [-0.5, 9.2] (raw 6.1 vs 3.5). Not less predictable -> aggregation does not visibly hide predictability. Added to RQ1 style sentence. 8pp, 0 undefined, anon 0. Committed.
- 09:05: New 5-persona ICAIF grader (tools/review/icaif_grader.md) run: Overall 3/3/3/3/3, Clarity 2.5/3/2.5/2.5/3, Novelty 3/3/2.5/3/3, Tech 4/3.5/3.5/3.5/3.5. All 5: 71% gap unexplained; 4/5: density. Misreads: quarter-resampled CI already reported; E2E classifier already has fund identity; sells spread is per filing window not per quarter. Valid: DGTW primary, equivalence margin, FM in title oversells, new positions thin.
- 09:06: EX-ANTE TEST DESIGN (before running): can predictable funds be identified from TRAINING data only? Predictor: fund majority-action share in training labels (2013Q3-2020Q4). Hypothesis: funds with lower training majority share gain more in test. Stats: (a) Spearman rho of training majority share vs test gain, fund bootstrap CI; (b) gain for funds with training majority share < 0.5 vs >= 0.5, difference with CI. Hand-picked primary; ADV, long-only replication. Report all.
- 09:08: EX-ANTE RESULT (src/exante.py): funds with training majority share <0.5 gain more in test: hand-picked +3.9 [-0.8, 9.2] (6.0 vs 2.1), ADV +3.7 [0.2, 7.5], long-only +8.4 [3.4, 13.6]; Spearman rho -0.09/-0.14/-0.34. Added to RQ1 + abstract. Title -> "How Predictable Are Hedge Fund Trades? Habit versus Selection in 13F Filings". RQ1 robustness prose condensed (departure stats, AUC, validation-year range cut). 8pp, 0 undefined, anon 0. Committed.
- 09:14: 5-persona regrade after ex-ante/title: Overall 3/3.5/3/3/3.5 = 3.2 (from 3.0). Two weak accepts (finance prof, generalist). Clarity 3/2.5/2.5/2.5/3. No reviewer noticed the ex-ante result (generalist even asked for it) -> buried; surface in intro/Figure 2. Top asks: 71% gap, density, large-trade row (-3.1 long-only) prominence, DGTW primary RQ3, dollar-weighted labels.
- 09:28: RQ3 primary switched to size-momentum matched returns (Holm recomputed within sample): none significant (hand-picked sells +0.35, t 1.8, Holm .17); raw spreads secondary; text says switch made after review. Large-trades sentence in RQ1 (HF keep +2.9/+3.2, long-only -3.1, N-PORT -0.1). 71% paragraph = ruled-out list + oracle bound (71% needs stock-level info). Intro: ex-ante bullet, 71% bullet rewritten. RQ2 condensed. 8pp, 0 undefined, anon 0. NOT committed (awaiting user).
- 09:35: Regrade after matched-RQ3/71%/large-trades/RQ2 cuts: Overall 3x5 = 3.0 (prev 3.2; within run-to-run noise ~0.2). Clarity 2.5/3/2.5/2.5/2.5. Persistent asks: density (intro 6 contributions), define "habit", fund-wide-scaling labels as headline, FM tuning/multivariate, Form ADV as lead sample, economic payoff. Uncommitted.
- 10:14: Morning run: backup ok; all pipeline/hypothesis/label tests long done. Restructure: intro contributions 6 -> 4, "habit" defined (fund majority action in training data). 8pp, 0 undefined, anon 0. Regrade skipped per user. Not committed.
- 10:34: Hourly check: backup ok; pipeline steps all done; no regrade (user preference). Remaining open items change the paper headline (Form ADV lead sample, fund-wide-scaling labels) -> waiting for user decision.
- 10:52: Form ADV now lead sample in abstract + RQ1 opening; fund-wide-scaling labels co-headline with CIs (label_robustness.py now bootstraps): ADV +2.8 [1.1, 4.8], hand-picked +3.4 [1.4, 5.7], long-only +6.0 [3.8, 8.6]; habit baseline drops 2.6-3.9 pts net of scaling (part of habit is flow-like). Reproduced raw gains exactly. Table 1 still hand-picked detail. 8pp, 0 undefined, anon 0. Not committed.
- 10:59: REPLICATION PLAN (user asked to redo Cohen et al.): no public repo/data found; their Morningstar holdings come from SEC N-30D/N-CSR/N-Q/N-PORT. Plan: (1) pilot-parse N-Q/N-CSR schedules of investments for a few active equity funds; (2) build quarterly fund-level holdings 2004-2019 (N-Q + N-CSR) joined to existing N-PORT 2019+; (3) their protocol exactly: +-1% labels, per-fund LSTM, rolling 28q (20 train/8 test), their features where free; (4) report accuracy vs 71%, then explain gap by ablation (history length, data period, feature sets). Decision rule fixed now: if replication reaches >=65% the gap is data/period; if it stays near our ~56-62% the gap is construction or something not public. One SEC downloader at a time.
- 10:59: REPLICATION PILOT: Fidelity Contrafund N-Q 2004 parses with pandas.read_html into Common Stocks tables (name, shares, value). Hard parts: (a) no CUSIPs, only issuer names -> match to 13F issuer names (data/processed/legacy_issuers.parquet) for CUSIPs; (b) one filing can hold several series; (c) fund selection must mimic their 1,706 active US equity funds. Next: fund list via N-PORT series already in data + EDGAR series/class files, then batch download (one SEC downloader at a time).
- 11:02: Replication downloader running (src/nq_download.py; index.htm header fix). DOLLAR-WEIGHTED DESIGN (before running): per-fund accuracy weighting each test position by its $ value at t-1 (13F/N-PORT holdings), LightGBM minus majority, mean over funds, fund-bootstrap CI; all 13F samples. Also gain on initiations-excluded set unchanged. Report all.
- 11:03: LSV DESIGN (before running): Lakonishok-Shleifer-Vishny herding per stock-quarter, leave-one-fund-out, from other sample funds trading it (>=3 traders): HM = |p - pbar_q| - E|B(n,pbar_q)/n - pbar_q|. Same test as H3: top minus bottom LSV tercile in per-fund LightGBM gain, fund bootstrap. dollar-weighted result logged: ADV +3.8 [1.3,7.2], HP +3.2 [1.3,5.7], LO +3.9 [1.1,7.2]; in paper.
- 11:04: LSV RESULT: top-minus-bottom LSV tercile gain HP -1.6 [-3.3,-0.1], ADV -0.7 [-1.8,0.3], LO -0.9 [-2.8,0.7]; same sign as own measure; added to crowding sentence. 8pp, 0 undefined, anon 0.
- 11:04: LSTM SWEEP DESIGN (before running): hand-picked, pooled LSTM, grid hidden {16,32,64,128} x lr {1e-3,2e-3,5e-3}; pick by 2021 validation loss; report chosen config test fund accuracy/gain vs majority, plus all 12 (no test-based selection). Question: does tuning make the LSTM beat LightGBM (60.7%)?
- 11:06: Pasted review: (1) Table 3 N-PORT swap NOT present in current table (individual +2.8, families +2.3 in both rows) - old PDF; (2) replication running; (3) added threats sentence: long-only 13F comparison shares 13F blind spots. 8pp ok.
- 11:09: LSTM SWEEP RESULT: chosen (h64, lr1e-3) 61.2% fund acc, gain +4.5; all 12 in 60.0-61.5%. Tuning does not change the model-class conclusion. In paper.
- 11:10: FM SWEEP DESIGN (before running): Chronos-2 end-to-end classifier, encoder lr {3e-5, 1e-4} (1e-5 already run), 8 epochs, epoch chosen on 2021 accuracy as before; report each test gain. Question: does tuning make it beat LightGBM (+4.1)?
- 2026-12-11 hourly: backup ok; legacy download done; N-Q download 25/145 trusts; Chronos lr sweep epoch 2 (lr 3e-5); fixed parse crash on docs lxml can't read (skip them).

## 2026-12-11 Pre-specified designs (written BEFORE running), items 2-5
- E2 economic value (src/econ_value.py): test period, per sample. Each quarter t, stock signal = mean over funds holding it of (p_buy - p_sell) for quarter t+1 trades (LightGBM) vs same from habit (majority action coded +1/0/-1). Long top quintile, short bottom quintile, equal weight, return over quarter t+1 (prediction date to next quarter end, i.e. while trades happen). Report mean quarterly spread, NW t (1 lag), turnover, net of 10 bps one-way cost (and break-even cost). Primary: LightGBM spread minus habit spread. Holm across 3 samples.
- E3 who is predictable (src/who_gains2.py): per fund traits from TRAINING period only: log portfolio value, fund age (years since first 13F), turnover (share of non-hold actions), top-10 concentration, n holdings, majority share. OLS of per-fund test gain on standardized traits, fund bootstrap CIs (2000). Primary trait: majority share (already reported); others exploratory, reported all.
- E4 trade size (src/trade_size.py): target = log((shares+1)/(shares_prev_adj+1)) clipped to [-3,3] on existing positions; LightGBM regressor, same features and split as RQ1. Baseline: per-fund training median. Metric: out-of-sample R^2 vs baseline and Spearman; fund-bootstrap CI on per-fund R^2 gain. Secondary: rows where label != HOLD only.
- E5 market regimes (src/regimes.py): long-history rolling preds (hand-picked from 2008; ADV/long-only from 2013). Stress quarters fixed: 2008Q3-2009Q1, 2011Q3, 2015Q3, 2018Q4, 2020Q1-Q2, 2022Q1-Q3 (drawdowns of 10%+). Gain (model minus habit) in stress vs calm; fund-bootstrap CI on the difference.
- 2026-12-11 RESULTS (pre-specified designs above; not yet in paper):
  E2 econ value: LightGBM long-short gross per quarter: hand-picked -1.01% (t -1.9), ADV -0.52% (t -1.3), long-only -0.04%; model minus habit all n.s. (Holm p 1.0). Turnover ~55-62%/q. No tradable value. experiments/econ_value.csv
  E5 regimes: gain stress vs calm diff: hand-picked -0.3 [-1.9,1.3], ADV +0.3 [-1.2,1.7], long-only -0.8 [-4.2,3.2]. Gains stable in stress. experiments/regimes.csv
  E3 traits (exploratory): log n holdings +4.3/SD [0.9,11.0] hand-picked, +4.1 [0.8,7.2] ADV; turnover -4.9 [-9.5,-1.9] ADV; size, age, concentration n.s. experiments/who_gains2.csv
  E4 trade size: R^2 vs fund-median baseline pooled 0.12 hand-picked, 0.15 ADV, 0.03 long-only; median fund 0.13 [0.10,0.16], 0.17 [0.13,0.21], 0.07 [0.05,0.10]. experiments/trade_size.csv
- 2026-12-11: E2-E5 added to paper via macros (new_tests in make_numbers.py): RQ1 sentence (traits, stress, trade size), RQ3 takeaway (not tradable), abstract trade-size sentence. Both PDFs 8 pages, 0 undefined, anonymity 0. Not committed.
