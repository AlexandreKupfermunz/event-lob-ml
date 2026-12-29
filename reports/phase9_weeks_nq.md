# Phase 9 on 11 weeks: prediction of the price, NQ

Written by `scripts/report_price.py`. Do not edit by hand. The rules and the conclusions are in the journal (2026-12-28).

- Training: 8 weeks. Settings and stop: week of 2026-03-01. Test: weeks of 2026-04-19 and 2026-06-07.
- References: v0 = time, calendar, spread, barrier. v1 = v0 + last 2048 messages. v3 = v1 + ES. v5 = v3 + last 10 s. v6 = v3 + 10 levels of the book.
- `messages`: transformer, last 2048 messages. `summaries`: the same, and 40,320 older messages in 240 summaries.
- Every model is measured on the same decisions, one every 5 seconds.
- Intervals: 95%, blocks of 15 minutes.

## Main test: 10 s, 09:30-16:00, 260 blocks, 46,790 decisions

Best reference, chosen on the choice week: **logistic_v5**.

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v0 | 0.37% [0.19%, 0.54%] | 0.31% | 0.43% | 0.37% [0.19%, 0.54%] | -0.00% [-0.00%, 0.00%] | 0.489 | none |
| logistic_v1 | 2.91% [2.39%, 3.43%] | 3.27% | 2.54% | 2.95% [2.44%, 3.47%] | -0.05% [-0.09%, -0.01%] | 0.631 | 0.507 |
| logistic_v3 | 3.06% [2.53%, 3.60%] | 3.27% | 2.86% | 3.12% [2.58%, 3.65%] | -0.05% [-0.09%, -0.01%] | 0.634 | 0.507 |
| logistic_v5 | 3.26% [2.73%, 3.80%] | 3.50% | 3.03% | 3.29% [2.76%, 3.83%] | -0.03% [-0.07%, 0.01%] | 0.640 | 0.510 |
| logistic_v6 | 3.34% [2.79%, 3.88%] | 3.34% | 3.34% | 3.40% [2.86%, 3.95%] | -0.06% [-0.10%, -0.03%] | 0.642 | 0.507 |
| lightgbm_v0 | 0.03% [0.02%, 0.04%] | 0.02% | 0.04% | 0.03% [0.02%, 0.04%] | -0.00% [-0.00%, 0.00%] | 0.473 | none |
| lightgbm_v1 | 3.34% [2.81%, 3.89%] | 3.54% | 3.15% | 3.36% [2.82%, 3.90%] | -0.01% [-0.04%, 0.02%] | 0.642 | 0.510 |
| lightgbm_v3 | 2.95% [2.41%, 3.50%] | 3.57% | 2.33% | 2.98% [2.44%, 3.53%] | -0.03% [-0.06%, 0.00%] | 0.630 | 0.507 |
| lightgbm_v5 | 3.45% [2.89%, 4.02%] | 3.97% | 2.93% | 3.43% [2.86%, 4.00%] | 0.02% [-0.01%, 0.06%] | 0.646 | 0.517 |
| lightgbm_v6 | 3.12% [2.59%, 3.67%] | 3.54% | 2.71% | 3.15% [2.62%, 3.69%] | -0.03% [-0.06%, 0.01%] | 0.635 | 0.507 |
| messages | 3.78% [3.16%, 4.40%] | 3.31% | 4.26% | 3.82% [3.19%, 4.44%] | -0.03% [-0.08%, 0.01%] | 0.665 | 0.509 |
| summaries | 4.11% [3.55%, 4.69%] | 4.10% | 4.13% | 4.11% [3.54%, 4.68%] | 0.01% [-0.01%, 0.03%] | 0.662 | 0.511 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first model | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| 10 s of past, logistic: logistic_v5 - logistic_v3 | 0.20% [0.16%, 0.24%] | 0.22% | 0.17% | 0.02% [0.01%, 0.03%] | no |
| 10 levels of the book, logistic: logistic_v6 - logistic_v3 | 0.27% [0.21%, 0.35%] | 0.07% | 0.48% | -0.01% [-0.03%, 0.01%] | no |
| 10 s of past, lightgbm: lightgbm_v5 - lightgbm_v3 | 0.50% [0.35%, 0.65%] | 0.40% | 0.59% | 0.05% [0.02%, 0.08%] | no |
| 10 levels of the book, lightgbm: lightgbm_v6 - lightgbm_v3 | 0.17% [0.11%, 0.23%] | -0.03% | 0.37% | 0.00% [-0.02%, 0.02%] | no |
| Transformer against the best reference: messages - logistic_v5 | 0.52% [0.22%, 0.82%] | -0.19% | 1.23% | -0.00% [-0.05%, 0.04%] | no |
| Do the summaries help?: summaries - messages | 0.33% [0.07%, 0.59%] | 0.79% | -0.13% | 0.04% [0.00%, 0.08%] | no |
| Transformer with summaries against the best reference: summaries - logistic_v5 | 0.85% [0.70%, 1.01%] | 0.61% | 1.10% | 0.04% [0.01%, 0.07%] | no |

### Day by day

| Day | Neither | logistic_v5 | messages | summaries |
|---|---:|---:|---:|---:|
| 2026-04-20 | 28.8% | 1.44% | 1.60% | 2.08% |
| 2026-04-21 | 34.2% | 5.62% | 5.40% | 6.12% |
| 2026-04-22 | 27.8% | 2.68% | 2.29% | 3.31% |
| 2026-04-23 | 31.0% | 3.90% | 3.81% | 4.73% |
| 2026-04-24 | 25.5% | 3.85% | 3.44% | 4.27% |
| 2026-06-08 | 22.0% | 4.13% | 4.39% | 4.50% |
| 2026-06-09 | 22.4% | 3.22% | 4.26% | 4.73% |
| 2026-06-10 | 22.2% | 1.91% | 3.73% | 3.59% |
| 2026-06-11 | 21.6% | 2.68% | 4.62% | 3.68% |
| 2026-06-12 | 27.1% | 3.20% | 4.30% | 4.13% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5, top 1% | 1.3% | 624 | 48.7% | 1.38 | 6.45 | -5.07 | [-6.90, -3.21] |
| logistic_v5, top 2% | 2.7% | 1,235 | 47.0% | 0.49 | 6.03 | -5.54 | [-6.85, -4.23] |
| logistic_v5, top 5% | 6.0% | 2,728 | 46.2% | 0.31 | 5.51 | -5.20 | [-6.15, -4.28] |
| messages, top 1% | 2.1% | 976 | 46.2% | 0.25 | 6.33 | -6.08 | [-8.22, -3.89] |
| messages, top 2% | 3.6% | 1,628 | 47.4% | 0.71 | 6.19 | -5.48 | [-7.05, -3.92] |
| messages, top 5% | 7.2% | 3,229 | 46.8% | 0.67 | 5.91 | -5.24 | [-6.10, -4.38] |
| summaries, top 1% | 1.5% | 704 | 45.0% | -0.28 | 3.76 | -4.04 | [-5.29, -2.89] |
| summaries, top 2% | 2.8% | 1,263 | 45.1% | 0.23 | 3.88 | -3.66 | [-4.51, -2.83] |
| summaries, top 5% | 5.9% | 2,649 | 45.9% | 0.44 | 4.15 | -3.71 | [-4.36, -3.09] |

### Settings

| Model | Kept setting (loss of each try on the choice week) |
|---|---:|
| logistic_v0 | 0.1 (0.0001: 1.1082; 0.001: 1.1081; 0.01: 1.1074; 0.1: 1.1032) |
| logistic_v1 | 0.0001 (0.0001: 1.0620; 0.001: 1.0625; 0.01: 1.0678; 0.1: 1.0862) |
| logistic_v3 | 0.0001 (0.0001: 1.0535; 0.001: 1.0543; 0.01: 1.0626; 0.1: 1.0881) |
| logistic_v5 | 0.0001 (0.0001: 1.0526; 0.001: 1.0532; 0.01: 1.0593; 0.1: 1.0748) |
| logistic_v6 | 0.0001 (0.0001: 1.0520; 0.001: 1.0524; 0.01: 1.0594; 0.1: 1.0856) |
| lightgbm_v0 | 7 leaves, 50 windows (7 leaves, 50 windows: 1.0961; 7 leaves, 200 windows: 1.0961; 15 leaves, 50 windows: 1.0961; 15 leaves, 200 windows: 1.0961) |
| lightgbm_v1 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0599; 7 leaves, 200 windows: 1.0595; 15 leaves, 50 windows: 1.0590; 15 leaves, 200 windows: 1.0583) |
| lightgbm_v3 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0576; 7 leaves, 200 windows: 1.0573; 15 leaves, 50 windows: 1.0555; 15 leaves, 200 windows: 1.0550) |
| lightgbm_v5 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0737; 7 leaves, 200 windows: 1.0736; 15 leaves, 50 windows: 1.0542; 15 leaves, 200 windows: 1.0538) |
| lightgbm_v6 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0560; 7 leaves, 200 windows: 1.0558; 15 leaves, 50 windows: 1.0540; 15 leaves, 200 windows: 1.0536) |
| messages | step 19,230 |
| summaries | step 20,512 |

## Second test: 60 s, 09:30-16:00, 260 blocks, 46,791 decisions

Best reference, chosen on the choice week: **logistic_v5**.

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Skill | Week of 2026-04-19 | Week of 2026-06-07 | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v0 | -0.40% [-0.73%, -0.07%] | 0.50% | -1.32% | -0.40% [-0.73%, -0.07%] | -0.00% [-0.01%, 0.00%] | 0.525 | none |
| logistic_v1 | 1.62% [0.84%, 2.44%] | 2.95% | 0.27% | 1.64% [0.86%, 2.45%] | -0.02% [-0.04%, 0.01%] | 0.623 | 0.504 |
| logistic_v3 | 1.68% [0.86%, 2.53%] | 2.90% | 0.43% | 1.71% [0.90%, 2.56%] | -0.03% [-0.06%, -0.01%] | 0.623 | 0.500 |
| logistic_v5 | 1.77% [0.95%, 2.64%] | 3.03% | 0.49% | 1.82% [1.00%, 2.68%] | -0.05% [-0.07%, -0.01%] | 0.627 | 0.499 |
| logistic_v6 | 2.07% [1.32%, 2.88%] | 2.88% | 1.25% | 2.11% [1.36%, 2.91%] | -0.04% [-0.07%, -0.01%] | 0.629 | 0.500 |
| lightgbm_v0 | 0.02% [-0.01%, 0.04%] | 0.02% | 0.01% | 0.02% [-0.00%, 0.04%] | -0.00% [-0.01%, 0.01%] | 0.488 | none |
| lightgbm_v1 | 1.35% [0.54%, 2.23%] | 3.02% | -0.35% | 1.38% [0.57%, 2.24%] | -0.02% [-0.05%, 0.01%] | 0.615 | 0.506 |
| lightgbm_v3 | 0.20% [0.05%, 0.35%] | 0.46% | -0.06% | 0.20% [0.05%, 0.34%] | 0.01% [-0.01%, 0.02%] | 0.542 | 0.509 |
| lightgbm_v5 | 1.22% [0.31%, 2.18%] | 3.27% | -0.87% | 1.27% [0.37%, 2.23%] | -0.05% [-0.09%, -0.02%] | 0.621 | 0.499 |
| lightgbm_v6 | 0.78% [-0.12%, 1.74%] | 2.95% | -1.43% | 0.85% [-0.05%, 1.80%] | -0.07% [-0.10%, -0.04%] | 0.605 | 0.493 |
| messages | 2.78% [2.05%, 3.54%] | 3.05% | 2.50% | 2.81% [2.09%, 3.56%] | -0.03% [-0.08%, 0.02%] | 0.646 | 0.503 |
| summaries | 2.86% [2.04%, 3.74%] | 3.71% | 2.00% | 2.86% [2.04%, 3.74%] | -0.00% [-0.03%, 0.03%] | 0.656 | 0.505 |

### Questions

Rule: at least 1%, interval above 0, and above 0 in each week.

| Skill added by the first model | Both weeks | Week of 2026-04-19 | Week of 2026-06-07 | Direction part | Rule reached |
|---|---:|---:|---:|---:|---:|
| 10 s of past, logistic: logistic_v5 - logistic_v3 | 0.09% [0.07%, 0.12%] | 0.13% | 0.05% | -0.01% [-0.02%, -0.00%] | no |
| 10 levels of the book, logistic: logistic_v6 - logistic_v3 | 0.40% [0.28%, 0.52%] | -0.02% | 0.82% | -0.01% [-0.02%, 0.00%] | no |
| 10 s of past, lightgbm: lightgbm_v5 - lightgbm_v3 | 1.02% [0.20%, 1.88%] | 2.81% | -0.82% | -0.06% [-0.10%, -0.02%] | no |
| 10 levels of the book, lightgbm: lightgbm_v6 - lightgbm_v3 | 0.58% [-0.23%, 1.43%] | 2.48% | -1.37% | -0.08% [-0.11%, -0.05%] | no |
| Transformer against the best reference: messages - logistic_v5 | 1.01% [0.62%, 1.39%] | 0.02% | 2.01% | 0.02% [-0.03%, 0.06%] | **yes** |
| Do the summaries help?: summaries - messages | 0.09% [-0.25%, 0.41%] | 0.67% | -0.50% | 0.03% [-0.03%, 0.08%] | no |
| Transformer with summaries against the best reference: summaries - logistic_v5 | 1.09% [0.84%, 1.35%] | 0.68% | 1.51% | 0.04% [0.00%, 0.09%] | **yes** |

### Day by day

| Day | Neither | logistic_v5 | messages | summaries |
|---|---:|---:|---:|---:|
| 2026-04-20 | 23.9% | 0.33% | 0.66% | 1.02% |
| 2026-04-21 | 30.5% | 5.83% | 6.13% | 6.68% |
| 2026-04-22 | 22.9% | 2.37% | 2.19% | 3.24% |
| 2026-04-23 | 25.4% | 4.66% | 4.87% | 5.49% |
| 2026-04-24 | 22.2% | 1.85% | 1.29% | 2.04% |
| 2026-06-08 | 16.2% | 2.28% | 2.61% | 3.34% |
| 2026-06-09 | 16.6% | -1.05% | 2.02% | 2.91% |
| 2026-06-10 | 16.7% | -3.07% | 1.25% | -1.26% |
| 2026-06-11 | 19.8% | -0.18% | 2.38% | 0.19% |
| 2026-06-12 | 28.2% | 4.32% | 4.18% | 4.73% |

### Trades

One position at a time. Means in ticks. No latency, no slippage.

| Model | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_v5, top 1% | 1.3% | 549 | 50.6% | -0.45 | 5.65 | -6.09 | [-10.35, -1.94] |
| logistic_v5, top 2% | 2.4% | 998 | 49.9% | -0.34 | 5.58 | -5.92 | [-8.93, -2.86] |
| logistic_v5, top 5% | 5.5% | 2,014 | 48.1% | -1.00 | 5.41 | -6.41 | [-8.76, -4.17] |
| messages, top 1% | 0.2% | 111 | 56.8% | 7.58 | 5.99 | 1.59 | [-8.31, 11.75] |
| messages, top 2% | 0.6% | 240 | 52.9% | 5.30 | 5.82 | -0.52 | [-6.78, 5.69] |
| messages, top 5% | 1.6% | 632 | 52.4% | 4.23 | 5.42 | -1.18 | [-5.32, 2.96] |
| summaries, top 1% | 2.6% | 923 | 48.2% | 0.16 | 6.51 | -6.35 | [-9.86, -2.88] |
| summaries, top 2% | 4.7% | 1,457 | 49.4% | 0.54 | 6.33 | -5.80 | [-8.64, -2.91] |
| summaries, top 5% | 9.0% | 2,368 | 50.3% | 1.24 | 6.14 | -4.90 | [-7.21, -2.58] |

### Settings

| Model | Kept setting (loss of each try on the choice week) |
|---|---:|
| logistic_v0 | 0.1 (0.0001: 1.0879; 0.001: 1.0877; 0.01: 1.0862; 0.1: 1.0800) |
| logistic_v1 | 0.0001 (0.0001: 1.0543; 0.001: 1.0547; 0.01: 1.0589; 0.1: 1.0714) |
| logistic_v3 | 0.0001 (0.0001: 1.0494; 0.001: 1.0497; 0.01: 1.0554; 0.1: 1.0729) |
| logistic_v5 | 0.0001 (0.0001: 1.0488; 0.001: 1.0490; 0.01: 1.0533; 0.1: 1.0648) |
| logistic_v6 | 0.001 (0.0001: 1.0512; 0.001: 1.0507; 0.01: 1.0533; 0.1: 1.0713) |
| lightgbm_v0 | 15 leaves, 50 windows (7 leaves, 50 windows: 1.0727; 7 leaves, 200 windows: 1.0729; 15 leaves, 50 windows: 1.0727; 15 leaves, 200 windows: 1.0729) |
| lightgbm_v1 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0707; 7 leaves, 200 windows: 1.0696; 15 leaves, 50 windows: 1.0709; 15 leaves, 200 windows: 1.0536) |
| lightgbm_v3 | 7 leaves, 50 windows (7 leaves, 50 windows: 1.0695; 7 leaves, 200 windows: 1.0711; 15 leaves, 50 windows: 1.0695; 15 leaves, 200 windows: 1.0710) |
| lightgbm_v5 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0617; 7 leaves, 200 windows: 1.0623; 15 leaves, 50 windows: 1.0620; 15 leaves, 200 windows: 1.0505) |
| lightgbm_v6 | 15 leaves, 200 windows (7 leaves, 50 windows: 1.0722; 7 leaves, 200 windows: 1.0697; 15 leaves, 50 windows: 1.0724; 15 leaves, 200 windows: 1.0501) |
| messages | step 20,512 |
| summaries | step 19,230 |
