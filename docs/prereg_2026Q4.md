# Locked test on 2026Q4 (written 2026-12-24)

Quarter-end 2026-12-31; 13F reports are due 2027-02-16 (45 days falls on Sunday 2027-02-14, and Monday 2027-02-15 is a federal holiday). No 2026Q4 13F data existed when this was written.

**Locked.** Model files in `benchmark/locked/` (SHA-256 in `meta.json`, checked at scoring): published features, H (fund identity + last three actions), M (H + mechanics), X (M + all other features). Trained on data to 2020, stopped early on 2021, seed 7. Majority baselines and fund codes are also in `meta.json`. No retraining, feature, label or sample change is allowed.

**Samples.** The Form ADV and hand-picked lists as they stand. Positions held at 2026Q3 in the 500-stock universe fixed at the end of 2026Q3; same label rule (1%), same split rule. A fund counts if it filed for both quarters. Form ADV inputs use only reports filed by the 2026Q3 deadline.

**Primary test.** Form ADV, mean per-fund gain of the published model over the fund majority; fund bootstrap, 2,000 draws, 95% interval. Success: interval above zero.

**Secondary tests** (reported with no claim of confirmation unless the interval excludes the stated value):
1. Trades weighted equally: M - H > 0, in each hedge-fund sample.
2. Trades weighted equally: H/X below 100%, in each sample.
3. Funds weighted equally: X - M (expected near zero).
4. The same three on 2026Q3 and 2026Q4 pooled, labelled as pooled.

**Already known.** On 2026Q3 the primary gain was +2.7 [0.4, 5.3] with these files; per-trade M - H was -0.4 [-4.6, 3.1] (Form ADV) and +1.7 [-1.8, 4.2] (hand-picked). One quarter has little power for the secondary tests.

**Reporting.** All results are reported whatever their direction. Any deviation (missing filers, data faults) is listed with the score before and after.

Run: build the quarter as in `holdout_build.py`, then `python src/locked_test.py score 2026-12-31 <suffix>`.
