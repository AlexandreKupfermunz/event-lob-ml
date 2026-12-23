# Phase 6: reference table, NQ

Summary written by hand, from `phase6_logistic.md` and `phase6_lightgbm.md` (Linux check of 2026-12-23).
One single week, 2 test days (2025-02-06 and 2025-02-07, day of the NFP). It tests the pipeline, it proves nothing about the market.

## Question

Can we predict which barrier NQ touches first: up, down or neither? The barrier is 0.75 times the expected move.

- Main test: 1 min, 09:30-16:00, 52 blocks of 15 minutes.
- Second test: 10 s, 09:30-10:30, 8 blocks. Its intervals are not reliable.
- Skill = improvement of the log loss against a naive model that always gives the frequencies of the training days.

## Skill, with 95% intervals

| Version | Logistic, 1 min | LightGBM, 1 min | Logistic, 10 s | LightGBM, 10 s |
|---|---|---|---|---|
| 0: time, calendar, spread, barrier | 1.18% [0.42, 2.01] | 1.27% [-0.15, 2.67] | 1.48% [0.45, 2.50] | 3.21% [0.96, 5.77] |
| 1: 0 + last 2048 messages | 2.94% [1.82, 4.14] | 2.57% [1.32, 3.84] | 4.78% [2.12, 8.10] | 4.39% [2.45, 6.89] |
| 2: 1 + slow past | 2.94% [1.63, 4.32] | 2.33% [0.85, 3.72] | 5.19% [2.37, 8.89] | 4.96% [2.07, 8.39] |
| 3: 1 + ES | 3.38% [2.09, 4.78] | 2.45% [1.30, 3.64] | 5.16% [3.04, 7.89] | 3.72% [2.11, 5.46] |
| 4: all | 2.98% [1.60, 4.43] | 2.42% [1.02, 3.76] | 5.46% [2.75, 9.00] | 4.23% [2.05, 6.92] |

All this skill is in the size of the move (is a barrier touched?). The direction part is between -0.55% and +0.06%.

## Trades after costs

The mean gain is negative in the 48 cases (2 models, 2 tests, 4 versions, top 1%, 2% and 5%). The cost is about 4 ticks per trade.

| Second test, top 5% | Won trades | Mean gain after costs |
|---|---|---|
| Logistic, versions 1 to 4 | 46% to 50% | -2.3 to -4.8 ticks |
| LightGBM, versions 1 to 4 | 41% to 55% | -0.6 to -5.0 ticks |

The ambition was 70%.

## What the transformer must beat

The reference is chosen on the validation days, never on the test.

- 1 min: logistic regression, version 3.
- 10 s: logistic regression version 3 and LightGBM version 4.

## Limits

- 2 or 3 training days, and a volatile week. The calendar feature is constant during the training, so the model knows nothing about the NFP.
- A placebo with false labels gives differences up to 0.8% between two versions of LightGBM. Small differences between versions prove nothing.
- No latency and no slippage in the trades.
