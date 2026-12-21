# Backlog (autonomous; highest priority first)

Rules: pre-specify each test in STATUS.md before running; never commit; no invented
results; numbers only via src/make_numbers.py macros; after paper edits both PDFs
8 pages, 0 undefined refs, anonymity grep 0; regrade only at item 18.
Mark items [x] when done; append new work found.

## Week 1: replication
- [x] 1. Finish Cohen replication chain (scratchpad/rep_chain.sh); apply decision rule (>=65% data/period; 56-62% construction).
- [x] 2. Three pre-specified ablations (cadence infeasible, logged): period (2006-12 vs 2013-19 blocks), cadence (N-PORT monthly vs quarterly-sampled), manager type (MF vs HF same pipeline).
- [x] 3. Investigate N-Q vs N-PORT HOLD-share gap (not split artifact; sensitivity pre-specified); sensitivity with stricter value check (x1.25) and stricter name match.
- [x] 4. Raise CUSIP match rate (fuzzy residual names, share-class/ADR names), looser fund-name matching in nq_split for more series.
- [x] 5. Re-run replication on improved data; report both if they differ.
- [x] 6. Paper: Why-not-71% paragraph, Figure 3 (gap71.py), abstract, contributions (+trade size, +replication), conclusion.

## Week 2: depth
- [x] 7. Mutual funds 2006-2026 under OUR protocol (main split) for direct comparison to hedge funds.
- [x] 8. Pre- vs post-2019 (era blocks, in paper) predictability of mutual funds (N-Q vs N-PORT eras).
- [x] 9. Trade-size test on long-history and mutual-fund samples.
- [x] 10. Fund-trait regression on mutual funds.
- [x] 11. Economic-value test on long history.
- [x] 12. Data section clarity + N-Q data paragraph (no net length).

## Week 3: writing
- [x] 13. Number/claim audit of every section vs CSVs/tables.
- [x] 14. Figure/table polish (fonts, captions, legibility).
- [x] 15. Online appendix (replication details, robustness tables, data notes) in paper/appendix.tex.
- [x] 16. Reference audit (DOIs, formats, new 2026-27 work).
- [x] 17. Terminology/notation/abbreviation consistency pass.
- [x] 18. One blind regrade (tools/review/icaif_grader.md, 5 personas); fix what is fixable.

## Week 4: release prep
- [x] 19. Fresh-clone reproduction test of anonymous repo on a small sample; fix breakages.
- [x] 20. Refresh ~/Projects/hedge-fund-13f-anonymous + identity scan.
- [x] 21. SSRN package draft (non-anonymous PDF, abstract, keywords) for the user.
- [x] 22. Final consistency pass; STATUS.md summary + suggested commit message.
- [ ] 23. Weekly: check whether ICAIF '27 CFP is posted; adapt format. (2026-12-21: not posted.)

## Needs the user (do not block on these)
- commits, anonymous upload, SSRN posting, human reader, decisions if a result changes the main claim.
- [x] 24. (from regrade, needs compute) Quarter-block bootstrap as co-primary CI for headline RQ1 gain (R2); seed variance for LSTM / fine-tuned Chronos (R3); FM on positions with >=20q history (R3,R4). Pre-spec each before running.
- [x] 25. (from regrade, writing) Reduce density: one headline number per RQ paragraph, move secondary intervals to appendix; state practical use (crowding/flow nowcast, trade size) in intro; say up front that new positions are a separate task.

## Follow-up paper (after ICAIF '27 submission; do not add to current paper)
Question: can institutional trade predictability itself be predicted out of sample?
- Formal decomposition of habit (fund-level direction) vs stock-selection predictability (reusable framework; check novelty vs conditional/hierarchical ranking literature).
- Pre-registered meta-model: training-period fund traits (action entropy, concentration, turnover, holding duration, past model gain) -> future incremental gain; strictly separate periods; report regardless of outcome.
- Generalization to unseen managers (leave-funds-out).
- Predictability across market regimes.
- Released evaluation framework for other studies.
