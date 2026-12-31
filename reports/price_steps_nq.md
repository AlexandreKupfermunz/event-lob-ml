# Price steps against the direct answer, NQ

Written by `scripts/report_price_steps.py`. Do not edit by hand. The rules are in the journal (2026-12-29).

- `summaries`: transformer with summaries of phase 9, answers up, down or neither.
- `steps`: the same transformer and the same training, but it writes the future step by step. 4,000 futures per decision.
- `corrected`: the size is corrected by two numbers, from the decisions of the same week that are over.
- Test: weeks of 2026-04-19 and 2026-06-07, already used several times for the price. A success is provisional until the final test.

## Main test: 10 s, 09:30-16:00, 260 blocks, 46,790 decisions

Skill against the naive model (0 = naive).

| Model | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5 | 3.26% [2.73%, 3.80%] | 3.50% | 3.03% | 3.29% [2.76%, 3.83%] | -0.03% [-0.07%, 0.01%] | 0.640 | 0.510 |
| summaries | 4.11% [3.55%, 4.69%] | 4.10% | 4.13% | 4.11% [3.54%, 4.68%] | 0.01% [-0.01%, 0.03%] | 0.662 | 0.511 |
| steps | 4.61% [4.00%, 5.25%] | 5.00% | 4.22% | 4.65% [4.03%, 5.29%] | -0.04% [-0.07%, -0.01%] | 0.677 | 0.502 |
| logistic_v5 corrected | 4.20% [3.64%, 4.78%] | 4.14% | 4.26% | 4.23% [3.68%, 4.81%] | -0.03% [-0.07%, 0.01%] | 0.666 | 0.510 |
| summaries corrected | 4.80% [4.19%, 5.43%] | 4.98% | 4.61% | 4.79% [4.18%, 5.42%] | 0.01% [-0.01%, 0.03%] | 0.680 | 0.511 |
| steps corrected | 5.00% [4.38%, 5.64%] | 5.13% | 4.87% | 5.04% [4.42%, 5.68%] | -0.04% [-0.07%, -0.01%] | 0.686 | 0.502 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first model | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| Are the steps better than the direct answer? | 0.20% [0.07%, 0.33%] | 0.15% | 0.25% | -0.05% [-0.08%, -0.02%] | no |
| The same, without the correction | 0.50% [0.30%, 0.71%] | 0.90% | 0.09% | -0.05% [-0.08%, -0.02%] | no rule |
| Steps against the best reference | 0.80% [0.65%, 0.95%] | 0.99% | 0.60% | -0.01% [-0.05%, 0.04%] | no rule |
| Direct answer against the best reference | 0.60% [0.45%, 0.75%] | 0.84% | 0.35% | 0.04% [0.01%, 0.07%] | no rule |

### Day by day

| Day | Neither | logistic_v5 corrected | summaries corrected | steps corrected |
|---|---:|---:|---:|---:|
| 2026-04-20 | 28.8% | 1.93% | 2.55% | 2.65% |
| 2026-04-21 | 34.2% | 6.67% | 7.66% | 7.95% |
| 2026-04-22 | 27.8% | 3.35% | 4.20% | 4.05% |
| 2026-04-23 | 31.0% | 4.59% | 5.41% | 5.49% |
| 2026-04-24 | 25.5% | 4.16% | 5.09% | 5.52% |
| 2026-06-08 | 22.0% | 3.96% | 4.24% | 4.08% |
| 2026-06-09 | 22.4% | 4.11% | 4.79% | 4.74% |
| 2026-06-10 | 22.2% | 3.72% | 4.04% | 4.67% |
| 2026-06-11 | 21.6% | 4.58% | 4.67% | 5.26% |
| 2026-06-12 | 27.1% | 4.94% | 5.32% | 5.58% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5 corrected, top 1% | 1.5% | 710 | 48.5% | 1.04 | 6.88 | -5.85 | [-7.84, -3.87] |
| logistic_v5 corrected, top 2% | 3.1% | 1,420 | 48.1% | 0.82 | 6.40 | -5.58 | [-6.90, -4.25] |
| logistic_v5 corrected, top 5% | 6.4% | 2,918 | 46.7% | 0.51 | 5.94 | -5.42 | [-6.36, -4.50] |
| summaries corrected, top 1% | 1.3% | 594 | 45.5% | -0.26 | 4.05 | -4.30 | [-5.69, -2.98] |
| summaries corrected, top 2% | 2.4% | 1,112 | 45.6% | 0.28 | 4.17 | -3.88 | [-4.85, -2.92] |
| summaries corrected, top 5% | 5.4% | 2,417 | 46.0% | 0.49 | 4.39 | -3.89 | [-4.62, -3.20] |
| steps corrected, top 1% | 1.1% | 500 | 48.0% | 1.10 | 5.95 | -4.85 | [-6.46, -3.50] |
| steps corrected, top 2% | 2.1% | 924 | 48.1% | 0.59 | 5.63 | -5.04 | [-6.16, -4.11] |
| steps corrected, top 5% | 4.3% | 1,869 | 47.0% | 0.25 | 5.30 | -5.06 | [-5.95, -4.23] |

Weights of `steps`: step 7,692.

## Second test: 60 s, 09:30-16:00, 260 blocks, 46,791 decisions

Skill against the naive model (0 = naive).

| Model | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5 | 1.77% [0.95%, 2.64%] | 3.03% | 0.49% | 1.82% [1.00%, 2.68%] | -0.05% [-0.07%, -0.01%] | 0.627 | 0.499 |
| summaries | 2.86% [2.04%, 3.74%] | 3.71% | 2.00% | 2.86% [2.04%, 3.74%] | -0.00% [-0.03%, 0.03%] | 0.656 | 0.505 |
| steps | 3.09% [2.17%, 4.07%] | 3.84% | 2.32% | 3.10% [2.19%, 4.09%] | -0.02% [-0.04%, 0.01%] | 0.660 | 0.499 |
| logistic_v5 corrected | 3.23% [2.47%, 4.03%] | 3.27% | 3.18% | 3.27% [2.52%, 4.08%] | -0.05% [-0.07%, -0.01%] | 0.660 | 0.499 |
| summaries corrected | 3.91% [3.08%, 4.79%] | 3.81% | 4.00% | 3.91% [3.08%, 4.78%] | -0.00% [-0.03%, 0.03%] | 0.677 | 0.505 |
| steps corrected | 3.96% [3.09%, 4.88%] | 4.05% | 3.85% | 3.97% [3.11%, 4.90%] | -0.02% [-0.04%, 0.01%] | 0.680 | 0.499 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first model | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| Are the steps better than the direct answer? | 0.05% [-0.13%, 0.23%] | 0.24% | -0.15% | -0.02% [-0.07%, 0.03%] | no |
| The same, without the correction | 0.22% [-0.02%, 0.46%] | 0.12% | 0.32% | -0.02% [-0.07%, 0.03%] | no rule |
| Steps against the best reference | 0.73% [0.48%, 0.97%] | 0.79% | 0.67% | 0.03% [-0.01%, 0.07%] | no rule |
| Direct answer against the best reference | 0.68% [0.47%, 0.91%] | 0.55% | 0.82% | 0.04% [0.00%, 0.09%] | no rule |

### Day by day

| Day | Neither | logistic_v5 corrected | summaries corrected | steps corrected |
|---|---:|---:|---:|---:|
| 2026-04-20 | 23.9% | 0.61% | 0.95% | 1.08% |
| 2026-04-21 | 30.5% | 6.28% | 6.96% | 7.45% |
| 2026-04-22 | 22.9% | 2.76% | 3.51% | 3.51% |
| 2026-04-23 | 25.4% | 4.63% | 5.49% | 5.59% |
| 2026-04-24 | 22.2% | 1.96% | 2.06% | 2.54% |
| 2026-06-08 | 16.2% | 2.93% | 3.92% | 3.64% |
| 2026-06-09 | 16.6% | 3.34% | 4.86% | 4.32% |
| 2026-06-10 | 16.7% | 2.50% | 2.76% | 3.32% |
| 2026-06-11 | 19.8% | 2.75% | 3.05% | 3.28% |
| 2026-06-12 | 28.2% | 4.36% | 5.37% | 4.68% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5 corrected, top 1% | 1.7% | 746 | 48.9% | -1.48 | 6.26 | -7.75 | [-11.80, -3.68] |
| logistic_v5 corrected, top 2% | 3.2% | 1,279 | 49.6% | -0.39 | 6.10 | -6.49 | [-9.75, -3.44] |
| logistic_v5 corrected, top 5% | 6.9% | 2,381 | 47.8% | -1.68 | 5.75 | -7.44 | [-9.78, -5.08] |
| summaries corrected, top 1% | 4.1% | 1,304 | 48.6% | -0.07 | 6.81 | -6.89 | [-10.10, -3.66] |
| summaries corrected, top 2% | 6.7% | 1,859 | 49.2% | 0.67 | 6.65 | -5.97 | [-8.77, -3.09] |
| summaries corrected, top 5% | 12.2% | 2,756 | 50.0% | 1.63 | 6.34 | -4.71 | [-7.03, -2.44] |
| steps corrected, top 1% | 1.3% | 499 | 50.9% | 3.71 | 5.17 | -1.46 | [-5.92, 3.02] |
| steps corrected, top 2% | 2.5% | 848 | 48.1% | 2.23 | 5.12 | -2.89 | [-6.22, 0.46] |
| steps corrected, top 5% | 6.1% | 1,800 | 47.7% | -0.16 | 5.11 | -5.27 | [-7.90, -2.73] |

Weights of `steps`: step 8,974.
