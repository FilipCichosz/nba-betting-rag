# Projection results (2026-12-01)

Walk-forward by month. Development: 2023-24 and 2024-25. Holdout: 2025-26 and 2026-27, design
frozen before scoring (code hash in the first run: c9bd99ca4843671c).

| Holdout | Book | Raw model | Calibrated model |
|---|---|---|---|
| Brier, closing lines | 0.2486 | 0.2578 | 0.2483 |
| Calibration error, closing lines | 0.0140 | 0.0679 | 0.0044 |

- Minutes MAE 4.79 vs 5.32 rolling average. Points MAE 4.49 vs 4.68.
- The raw model is worse than the bookmaker. Anchored to the book's price and calibrated on earlier
  months, it is slightly better: Brier gain x10,000 is +2.5 [0.2, 4.7] at close, +8.2 [5.1, 11.4]
  at open. Beyond a no-model bias fix: +1.1 [0.0, 2.2] at close, +6.2 [3.6, 8.9] at open.
- Simulated bets, 5% edge, open: +10.2% [5.4, 15.3] on 2,233 bets, 94% unders; 73% of those that
  moved moved our way. Close: +5.8% [-3.1, 14.8] on 487 bets, and -7.2% in 2026-27.
- Development, same rule at open: 2023-24 +6.5%, 2024-25 +1.0% [-2.5, 4.4].

## Read this before believing the profit
1. Opening lines carry no timestamp, so we cannot show they were available to bet, or for how much.
2. The edge is absent or unproven at closing prices, and 2024-25 shows none at all.
3. Nearly all bets are unders, in a few low-volume markets and one or two books.
4. The holdout was scored, then an evaluation bug was found: the opening-bet filter also used the
   closing price. Fixed and rescored. Before: +9.4% [4.4, 14.5] (`eval_holdout_original.md`).
   After: +10.2%. The bug did not create the result, but the holdout is no longer untouched.
5. Props exist only for part of 2025-26 (see PROGRESS.md), so it is not a full-season test.
6. Absences and injuries are not modelled. Projections assume the player plays.

Supported claim: the model adds information to opening lines and anticipates their movement.
Not supported: that this is a profitable betting strategy.
