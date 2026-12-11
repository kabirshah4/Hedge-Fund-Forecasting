# Restructure plan (draft; apply after the long-history results)

Goal: one sharp story, "direction is partly predictable, stock selection is not",
with the per-fund decomposition (fig_decompose.pdf) as the lead result. Fixes the
blind panels' clarity/novelty complaints (too dense, 71% chase, mostly nulls).

## New order (8 pages)
1. Intro (0.9 p): question; the decomposition as headline (habit ~50-60%,
   public data +4-6, known direction +3-4, selection ~33-40% still wrong);
   three contributions: decomposition benchmark, like-for-like test of [10]
   on hedge funds, foundation-model and news audit.
2. Data and method (1.5 p): samples as a short list; labels; models; splits.
   Move sample-construction detail and data quality to the repository.
3. Result 1, the decomposition (1 p): Fig. decompose; per-fund spread; median-0
   explanation (model repeats the majority for half the funds; +8 where it departs).
4. Result 2, why not 71% (1 p): one factor-at-a-time figure; long-history result
   (pre-2013) decides whether this stays a paragraph or becomes a section.
5. Result 3, foundation models and news (0.8-1 p, KEEP: user wants it, reviewers value it): one table: zero-shot, fine-tuned,
   embeddings, linear/MLP/end-to-end classifier heads, news, LLM, ChronoBERT.
6. Result 4, returns (0.6 p): RQ3 with power, plus the pre-registered fund-skill test.
7. Can the pipeline see signal? (0.4 p): planted rules, compact.
8. Discussion and threats (0.8 p).

## Cut or move to the repository
- Most robustness rows of Table samples (keep 5: HOLD band, large trades,
  net of scaling, yearly retrain, per-fund protocol).
- New-positions detail (keep one sentence), fund-families aside, size terciles,
  entry returns, LSTM-vs-LightGBM detail beyond one line.
- Duplicate numbers between text and tables.

## Pending inputs
- Long-history results (S1/S2/S3) -> section 4 and 6 sizes.
- End-to-end classifier rerun -> section 5 table.
