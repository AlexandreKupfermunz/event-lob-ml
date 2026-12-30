# Same-day learning on the price, NQ

Written by `scripts/report_same_day_price.py`. Do not edit by hand. The rules are in the journal (2026-12-29).

- Model: transformer with summaries, fine-tuned in phase 9 (weights kept at 10 s, used for the two horizons).
- `frozen`: never changed. `continuous`: learns every 30 min, and keeps the days before. `late`: the same, 24 hours late. `recalibrated`: frozen, with the size corrected by two numbers.
- Test: Tuesday to Friday of the weeks of 2026-04-19 and 2026-06-07.
- The learning is supposed to take no time.

## Message rate, chosen on the week of 2026-03-01

Loss of `continuous` at 10 s. 0 = it learns the prices only.

| Message rate | Loss |  |
|---|---:|---:|
| 0.0 | 1.0528 | **kept** |
| 3e-05 | 1.0533 |  |
| 0.0001 | 1.0543 |  |

## Main test: 10 s, 09:30-16:00, 208 blocks, 37,427 decisions

Skill against the naive model (0 = naive).

| Version | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 4.32% [3.69%, 4.98%] | 4.61% | 4.03% | 4.31% [3.68%, 4.98%] | 0.01% [-0.02%, 0.03%] | 0.668 | 0.510 |
| recalibrated | 5.15% [4.46%, 5.88%] | 5.59% | 4.71% | 5.14% [4.46%, 5.87%] | 0.01% [-0.02%, 0.03%] | 0.691 | 0.510 |
| late | 4.29% [3.52%, 5.10%] | 4.83% | 3.76% | 4.30% [3.52%, 5.10%] | -0.00% [-0.02%, 0.02%] | 0.674 | 0.509 |
| continuous | 4.69% [3.98%, 5.44%] | 5.09% | 4.29% | 4.70% [3.99%, 5.45%] | -0.01% [-0.03%, 0.01%] | 0.678 | 0.507 |
| logistic_v5 | 3.38% [2.78%, 4.02%] | 4.01% | 2.76% | 3.43% [2.83%, 4.06%] | -0.04% [-0.09%, 0.00%] | 0.646 | 0.509 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first version | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| 1. Does learning during the week help? continuous - frozen | 0.37% [0.02%, 0.74%] | 0.49% | 0.25% | -0.02% [-0.03%, -0.00%] | no |
| 2. Does the same day help more than 24 hours before? continuous - late | 0.40% [0.04%, 0.78%] | 0.26% | 0.53% | -0.01% [-0.02%, 0.01%] | no |
| 3. Is it more than a correction of the level of the volatility? continuous - recalibrated | -0.46% [-0.70%, -0.21%] | -0.50% | -0.42% | -0.02% [-0.03%, -0.00%] | no |
| Does the simple correction help? recalibrated - frozen | 0.83% [0.62%, 1.05%] | 0.99% | 0.67% | 0.00% [-0.00%, 0.00%] | no rule |
| Does learning 24 hours late help? late - frozen | -0.03% [-0.45%, 0.38%] | 0.22% | -0.27% | -0.01% [-0.02%, 0.00%] | no rule |
| Against the best reference, which does not learn continuous - logistic_v5 | 1.31% [0.90%, 1.71%] | 1.08% | 1.53% | 0.03% [-0.00%, 0.07%] | no rule |

### Day by day

| Day | Neither | frozen | recalibrated | late | continuous | logistic_v5 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-04-21 | 34.2% | 6.12% | 7.66% | 7.18% | 7.58% | 5.62% |
| 2026-04-22 | 27.8% | 3.31% | 4.20% | 3.84% | 3.50% | 2.68% |
| 2026-04-23 | 31.0% | 4.73% | 5.41% | 4.73% | 4.54% | 3.90% |
| 2026-04-24 | 25.5% | 4.27% | 5.09% | 3.55% | 4.75% | 3.85% |
| 2026-06-09 | 22.4% | 4.74% | 4.80% | 3.10% | 3.68% | 3.23% |
| 2026-06-10 | 22.2% | 3.59% | 4.05% | 2.39% | 4.24% | 1.91% |
| 2026-06-11 | 21.6% | 3.68% | 4.67% | 4.87% | 4.15% | 2.68% |
| 2026-06-12 | 27.1% | 4.13% | 5.32% | 4.68% | 5.07% | 3.20% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen, top 1% | 1.6% | 591 | 46.2% | -0.07 | 3.86 | -3.94 | [-5.36, -2.62] |
| frozen, top 2% | 2.8% | 1,033 | 46.1% | 0.61 | 4.05 | -3.44 | [-4.41, -2.52] |
| frozen, top 5% | 5.7% | 2,039 | 46.6% | 0.73 | 4.36 | -3.62 | [-4.41, -2.87] |
| late, top 1% | 1.4% | 493 | 45.2% | -0.26 | 3.60 | -3.85 | [-5.32, -2.47] |
| late, top 2% | 2.2% | 803 | 43.8% | -0.39 | 3.67 | -4.05 | [-5.16, -3.06] |
| late, top 5% | 4.3% | 1,547 | 44.3% | -0.12 | 3.94 | -4.06 | [-5.00, -3.17] |
| continuous, top 1% | 1.1% | 397 | 42.8% | -0.61 | 3.83 | -4.44 | [-6.04, -2.93] |
| continuous, top 2% | 1.9% | 710 | 44.2% | 0.01 | 3.87 | -3.86 | [-4.86, -2.87] |
| continuous, top 5% | 4.1% | 1,474 | 45.0% | 0.02 | 4.08 | -4.06 | [-4.93, -3.25] |

## Second test: 60 s, 09:30-16:00, 208 blocks, 37,427 decisions

Skill against the naive model (0 = naive).

| Version | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen | 3.15% [2.21%, 4.18%] | 4.22% | 2.07% | 3.15% [2.21%, 4.17%] | 0.00% [-0.03%, 0.04%] | 0.660 | 0.509 |
| recalibrated | 4.32% [3.36%, 5.36%] | 4.59% | 4.04% | 4.32% [3.36%, 5.35%] | 0.00% [-0.03%, 0.04%] | 0.689 | 0.509 |
| late | 3.66% [2.56%, 4.83%] | 4.18% | 3.14% | 3.68% [2.58%, 4.85%] | -0.02% [-0.05%, 0.01%] | 0.673 | 0.498 |
| continuous | 4.07% [3.07%, 5.14%] | 4.47% | 3.67% | 4.08% [3.08%, 5.15%] | -0.01% [-0.03%, 0.01%] | 0.683 | 0.502 |
| logistic_v5 | 1.89% [0.92%, 2.94%] | 3.70% | 0.05% | 1.93% [0.97%, 2.98%] | -0.05% [-0.08%, -0.01%] | 0.636 | 0.498 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first version | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| 1. Does learning during the week help? continuous - frozen | 0.92% [0.35%, 1.49%] | 0.25% | 1.60% | -0.01% [-0.04%, 0.02%] | no |
| 2. Does the same day help more than 24 hours before? continuous - late | 0.41% [-0.09%, 0.94%] | 0.29% | 0.53% | 0.01% [-0.01%, 0.04%] | no |
| 3. Is it more than a correction of the level of the volatility? continuous - recalibrated | -0.25% [-0.61%, 0.11%] | -0.13% | -0.37% | -0.01% [-0.04%, 0.02%] | no |
| Does the simple correction help? recalibrated - frozen | 1.17% [0.78%, 1.56%] | 0.38% | 1.97% | -0.00% [-0.00%, 0.00%] | no rule |
| Does learning 24 hours late help? late - frozen | 0.51% [-0.04%, 1.05%] | -0.04% | 1.07% | -0.02% [-0.05%, 0.01%] | no rule |
| Against the best reference, which does not learn continuous - logistic_v5 | 2.18% [1.48%, 2.89%] | 0.77% | 3.62% | 0.04% [0.00%, 0.07%] | no rule |

### Day by day

| Day | Neither | frozen | recalibrated | late | continuous | logistic_v5 |
|---|---:|---:|---:|---:|---:|---:|
| 2026-04-21 | 30.5% | 6.33% | 7.03% | 7.20% | 7.44% | 5.83% |
| 2026-04-22 | 22.9% | 3.12% | 3.66% | 3.50% | 3.08% | 2.37% |
| 2026-04-23 | 25.4% | 5.56% | 5.55% | 5.33% | 4.95% | 4.66% |
| 2026-04-24 | 22.2% | 1.78% | 2.04% | 0.58% | 2.31% | 1.85% |
| 2026-06-09 | 16.6% | 2.90% | 4.73% | 3.30% | 3.54% | -1.05% |
| 2026-06-10 | 16.7% | -0.62% | 2.75% | 0.63% | 3.25% | -3.07% |
| 2026-06-11 | 19.8% | 0.85% | 3.18% | 3.01% | 2.57% | -0.18% |
| 2026-06-12 | 28.2% | 5.03% | 5.45% | 5.51% | 5.25% | 4.32% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen, top 1% | 1.5% | 446 | 51.3% | 0.85 | 3.81 | -2.96 | [-5.69, -0.29] |
| frozen, top 2% | 2.6% | 714 | 51.4% | 1.43 | 4.06 | -2.63 | [-5.16, -0.02] |
| frozen, top 5% | 5.4% | 1,287 | 50.7% | 0.68 | 4.27 | -3.59 | [-6.08, -1.18] |
| late, top 1% | 0.4% | 116 | 43.1% | -13.19 | 5.66 | -18.85 | [-35.38, -3.35] |
| late, top 2% | 0.8% | 228 | 48.2% | -6.96 | 5.29 | -12.25 | [-23.01, -2.81] |
| late, top 5% | 2.9% | 696 | 47.8% | -3.03 | 5.21 | -8.24 | [-11.93, -4.56] |
| continuous, top 1% | 1.2% | 335 | 46.6% | -2.67 | 5.74 | -8.42 | [-13.81, -2.65] |
| continuous, top 2% | 2.1% | 542 | 49.1% | -0.72 | 5.60 | -6.32 | [-11.02, -1.42] |
| continuous, top 5% | 5.0% | 1,169 | 49.4% | 0.74 | 5.43 | -4.69 | [-7.95, -1.38] |
