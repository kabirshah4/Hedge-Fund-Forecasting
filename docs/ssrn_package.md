# SSRN submission package (draft; user uploads)

**When:** after the ICAIF submission deadline or acceptance. Check ICAIF '27 dual-submission/preprint rules first (ICAIF has allowed arXiv/SSRN preprints; confirm in the CFP). Upload the NAMED version (paper/main.pdf), never anonymous.pdf.

**Title:** How Predictable Are Hedge Fund Trades? Habit versus Selection in 13F Filings

**Author:** Kabir Shah (independent researcher; add school if desired). Contact email: user's choice.

**Abstract (SSRN limit 2,500 chars; this is 1398 chars, auto-extracted from main.pdf, re-extract after any change):**

Machine learning is reported to predict the direction of 71% of mutual fund managers’ trades. We ask whether hedge funds, seen only through quarterly 13F filings, are as predictable. One pipeline on free SEC filings and public market data from 2013 to 2026 predicts the buy, hold, or sell action on each existing position for hedge funds, long-only managers, and mutual funds. Three findings stand out. First, hedge fund trades are predictable mainly from habit: for 99 hedge funds selected by rule, gradient boosting beats each fund’s own majority action by +3.5 points of mean per-fund accuracy (+2.8 net of fund-wide scaling), but the median fund gains nothing; the gain sits in funds with no dominant action, which their training data already reveal. Trade size is more predictable than direction (15% of variance for Form ADV funds). Second, which stocks a fund trades is barely predictable (withinfund AUC 0.60), and individual mutual funds in our pipeline are as far from 71% as hedge funds; neither any factor we vary nor a public rebuild of their setting (207 funds from 2006: 56.8% vs. 55.9% for habit) closes that gap. Third, foundation models, whether zeroshot, fine-tuned, or used as features, and news add little beyond gradient boosting, and unpredicted trades earn no detectable extra return. Planted-rule tests show the pipeline would have found strong signals in its inputs. 

**Keywords:** hedge funds, 13F filings, trade predictability, time-series foundation models, lookahead bias, machine learning

**JEL codes:** G11 (portfolio choice; investment decisions), G23 (non-bank financial institutions; institutional investors), G14 (information and market efficiency), C53 (forecasting models), C45 (neural networks and related topics)

**Networks/eJournals to request:** FEN (Financial Economics Network): Capital Markets: Market Efficiency; Investment Management/Hedge Funds; Econometric Modeling: Capital Markets — Forecasting.

**Files:** paper/main.pdf (8 pp); optional online appendix paper/appendix.pdf as a second file or a link; code link (public repo once de-anonymized).

**Checklist before upload**
- [ ] main.pdf rebuilt from final source (tectonic main.tex), 8 pages
- [ ] abstract above re-extracted from the final PDF
- [ ] code repo public and linked in the paper (named version only)
- [ ] ICAIF preprint policy confirmed
