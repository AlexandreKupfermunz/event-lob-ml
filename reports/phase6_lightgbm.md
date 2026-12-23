# Phase 6: lightgbm baseline, NQ

Written by `scripts/run_baseline.py`. Do not edit by hand. The conclusions are in `reports/JOURNAL.md`.

Versions: 0 = time, calendar, spread, barrier. 1 = 0 + last 2048 messages. 2 = 1 + slow past. 3 = 1 + other market. 4 = 2 + 3 + slow past of the other market.
Test days: 2025-02-06, 2025-02-07. One week tests the pipeline, it proves nothing about the market.
Intervals: 95%, blocks of 15 minutes.

## Main test: 60 s, 09:30-16:00, 52 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Version | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.30% | 1.25% | 1.27% [-0.15%, 2.67%] | 1.27% [-0.15%, 2.66%] | 0.00% [-0.03%, 0.04%] | 0.598 / 0.618 | none |
| 1 | 2.96% | 2.18% | 2.57% [1.32%, 3.84%] | 2.62% [1.40%, 3.88%] | -0.05% [-0.14%, 0.03%] | 0.665 / 0.641 | 0.498 / 0.504 |
| 2 | 2.77% | 1.89% | 2.33% [0.85%, 3.72%] | 2.54% [1.18%, 3.87%] | -0.22% [-0.61%, 0.12%] | 0.691 / 0.632 | 0.497 / 0.522 |
| 3 | 2.89% | 2.01% | 2.45% [1.30%, 3.64%] | 2.45% [1.33%, 3.63%] | 0.00% [-0.10%, 0.10%] | 0.658 / 0.635 | 0.514 / 0.503 |
| 4 | 3.10% | 1.75% | 2.42% [1.02%, 3.76%] | 2.66% [1.39%, 3.93%] | -0.24% [-0.69%, 0.15%] | 0.688 / 0.628 | 0.507 / 0.510 |

Skill added by the first version. An interval that contains 0 proves nothing.

| Versions | Both rounds | Size part | Direction part |
|---|---:|---:|---:|
| 1 against 0 | 1.30% [0.62%, 2.03%] | 1.35% [0.66%, 2.09%] | -0.06% [-0.13%, 0.01%] |
| 2 against 1 | -0.24% [-0.94%, 0.44%] | -0.08% [-0.70%, 0.54%] | -0.16% [-0.53%, 0.15%] |
| 3 against 1 | -0.12% [-0.44%, 0.20%] | -0.18% [-0.48%, 0.13%] | 0.06% [-0.01%, 0.12%] |
| 4 against 2 | 0.09% [-0.24%, 0.45%] | 0.12% [-0.17%, 0.44%] | -0.02% [-0.19%, 0.15%] |

Skill added by lightgbm, against the logistic regression with the same features.

| Version | Both rounds | Size part | Direction part |
|---|---:|---:|---:|
| 0 | 0.09% [-0.96%, 1.05%] | 0.09% [-0.96%, 1.05%] | -0.00% [-0.02%, 0.01%] |
| 1 | -0.37% [-0.96%, 0.18%] | -0.46% [-1.03%, 0.07%] | 0.09% [0.02%, 0.16%] |
| 2 | -0.61% [-1.42%, 0.12%] | -0.70% [-1.39%, -0.07%] | 0.09% [-0.21%, 0.38%] |
| 3 | -0.93% [-1.45%, -0.43%] | -1.06% [-1.57%, -0.57%] | 0.13% [0.07%, 0.19%] |
| 4 | -0.56% [-1.23%, 0.07%] | -0.87% [-1.44%, -0.34%] | 0.31% [-0.04%, 0.66%] |

Trades of the two test days, one position at a time. Means in ticks. No latency. Version 0 has no trade: nothing in it makes a difference between up and down.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, top 1% | 0.4% | 118 | 51.7% | 2.30 | 3.94 | -1.64 | [-4.82, 1.90] |
| 1, top 2% | 1.2% | 254 | 45.3% | -0.59 | 3.80 | -4.39 | [-7.24, -1.83] |
| 1, top 5% | 3.8% | 516 | 44.8% | -0.65 | 3.67 | -4.32 | [-6.68, -2.10] |
| 2, top 1% | 1.3% | 71 | 40.8% | -2.17 | 4.10 | -6.27 | [-10.95, 5.44] |
| 2, top 2% | 2.2% | 114 | 43.9% | 0.09 | 3.81 | -3.72 | [-8.58, 5.27] |
| 2, top 5% | 5.1% | 218 | 47.2% | -0.34 | 3.81 | -4.14 | [-6.80, -0.62] |
| 3, top 1% | 0.8% | 182 | 47.8% | 0.23 | 3.65 | -3.42 | [-7.69, 0.14] |
| 3, top 2% | 1.8% | 334 | 50.0% | 1.95 | 3.54 | -1.59 | [-4.86, 1.72] |
| 3, top 5% | 4.5% | 598 | 49.8% | 0.85 | 3.76 | -2.91 | [-6.03, -0.22] |
| 4, top 1% | 0.9% | 76 | 42.1% | -2.39 | 3.59 | -5.99 | [-9.82, 0.00] |
| 4, top 2% | 1.8% | 104 | 48.1% | -0.45 | 3.50 | -3.95 | [-6.43, 0.70] |
| 4, top 5% | 4.4% | 177 | 45.2% | 0.44 | 3.55 | -3.12 | [-6.52, 3.56] |

## Second test: 10 s, 09:30-10:30, 8 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Version | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.03% | 1.38% | 3.21% [0.96%, 5.77%] | 3.24% [0.98%, 5.81%] | -0.03% [-0.06%, 0.01%] | 0.676 / 0.642 | none |
| 1 | 4.88% | 3.89% | 4.39% [2.45%, 6.89%] | 4.39% [2.45%, 6.90%] | -0.00% [-0.07%, 0.07%] | 0.673 / 0.690 | 0.498 / 0.525 |
| 2 | 6.54% | 3.38% | 4.96% [2.07%, 8.39%] | 5.30% [2.46%, 8.74%] | -0.34% [-0.60%, -0.12%] | 0.699 / 0.692 | 0.498 / 0.488 |
| 3 | 3.18% | 4.26% | 3.72% [2.11%, 5.46%] | 3.67% [2.06%, 5.44%] | 0.05% [-0.07%, 0.18%] | 0.676 / 0.695 | 0.522 / 0.522 |
| 4 | 5.27% | 3.19% | 4.23% [2.05%, 6.92%] | 4.61% [2.57%, 7.15%] | -0.38% [-0.58%, -0.19%] | 0.702 / 0.693 | 0.503 / 0.476 |

Skill added by the first version. An interval that contains 0 proves nothing.

| Versions | Both rounds | Size part | Direction part |
|---|---:|---:|---:|
| 1 against 0 | 1.18% [-0.22%, 3.17%] | 1.16% [-0.20%, 3.14%] | 0.02% [-0.03%, 0.09%] |
| 2 against 1 | 0.57% [-0.93%, 1.95%] | 0.91% [-0.47%, 2.22%] | -0.34% [-0.60%, -0.12%] |
| 3 against 1 | -0.67% [-1.71%, 0.18%] | -0.72% [-1.77%, 0.11%] | 0.05% [-0.03%, 0.14%] |
| 4 against 2 | -0.73% [-1.62%, 0.21%] | -0.69% [-1.72%, 0.36%] | -0.04% [-0.24%, 0.17%] |

Skill added by lightgbm, against the logistic regression with the same features.

| Version | Both rounds | Size part | Direction part |
|---|---:|---:|---:|
| 0 | 1.73% [-0.26%, 3.63%] | 1.76% [-0.24%, 3.67%] | -0.03% [-0.07%, 0.01%] |
| 1 | -0.39% [-1.41%, 0.63%] | -0.37% [-1.42%, 0.68%] | -0.02% [-0.06%, 0.02%] |
| 2 | -0.23% [-1.27%, 0.83%] | 0.06% [-0.88%, 1.10%] | -0.29% [-0.43%, -0.13%] |
| 3 | -1.44% [-2.80%, -0.28%] | -1.43% [-2.83%, -0.22%] | -0.01% [-0.09%, 0.08%] |
| 4 | -1.22% [-2.27%, -0.42%] | -0.99% [-2.10%, -0.16%] | -0.24% [-0.37%, -0.11%] |

Trades of the two test days, one position at a time. Means in ticks. No latency. Version 0 has no trade: nothing in it makes a difference between up and down.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1, top 1% | 0.9% | 63 | 38.1% | -0.95 | 4.68 | -5.63 | [-8.51, -4.01] |
| 1, top 2% | 1.6% | 101 | 40.6% | -0.50 | 4.80 | -5.30 | [-10.70, -2.25] |
| 1, top 5% | 4.1% | 234 | 40.6% | -0.79 | 4.04 | -4.83 | [-8.48, -2.67] |
| 2, top 1% | 5.7% | 154 | 38.3% | -1.65 | 3.93 | -5.58 | [-8.41, -2.20] |
| 2, top 2% | 9.4% | 236 | 41.5% | -1.73 | 3.88 | -5.61 | [-8.85, -2.49] |
| 2, top 5% | 15.4% | 354 | 41.2% | -1.31 | 3.68 | -4.99 | [-6.82, -3.05] |
| 3, top 1% | 0.9% | 58 | 55.2% | 3.03 | 4.84 | -1.81 | [-7.00, 2.13] |
| 3, top 2% | 1.8% | 109 | 55.0% | 3.20 | 4.08 | -0.88 | [-4.66, 1.95] |
| 3, top 5% | 4.4% | 229 | 55.0% | 3.26 | 3.88 | -0.63 | [-2.46, 1.21] |
| 4, top 1% | 5.3% | 131 | 42.0% | -2.98 | 4.24 | -7.22 | [-8.42, -3.95] |
| 4, top 2% | 7.8% | 178 | 47.2% | -1.30 | 4.13 | -5.43 | [-7.08, -1.49] |
| 4, top 5% | 12.9% | 291 | 47.4% | -0.06 | 3.86 | -3.91 | [-5.66, -1.43] |

## Most used features, version 4

Share of the total gain of the trees. One column per round and horizon.

| Feature | Round 1, 60 s | Round 2, 60 s | Round 1, 10 s | Round 2, 10 s |
|---|---:|---:|---:|---:|
| barrier_ticks | 18.0% | 13.9% | 12.0% | 10.5% |
| own_fast_duration | 11.0% | 6.9% | 9.6% | 8.9% |
| minutes_since_open | 7.1% | 8.7% | 4.7% | 5.4% |
| own_activity_ratio_60 | 2.4% | 5.1% | 4.7% | 8.8% |
| other_activity_ratio_60 | 2.7% | 5.2% | 4.0% | 5.0% |
| own_fast_range | 2.7% | 2.7% | 5.1% | 3.5% |
| other_activity_ratio_300 | 2.5% | 5.1% | 1.5% | 1.6% |
| other_fast_range | 2.8% | 1.2% | 3.1% | 1.7% |
| own_activity_ratio_300 | 2.0% | 2.4% | 1.1% | 3.2% |
| own_ofi_900 | 3.2% | 2.6% | 1.1% | 1.3% |

## Settings chosen on the validation day

|  | Chosen | Log loss of each try |
|---|---:|---:|
| Round 1, 60 s, version 0 | 7 leaves, 50 windows, 554 trees | 7 leaves, 50 windows: 1.0779; 7 leaves, 200 windows: 1.0887; 15 leaves, 50 windows: 1.0829; 15 leaves, 200 windows: 1.0887 |
| Round 1, 60 s, version 1 | 7 leaves, 50 windows, 435 trees | 7 leaves, 50 windows: 1.0582; 7 leaves, 200 windows: 1.0629; 15 leaves, 50 windows: 1.0613; 15 leaves, 200 windows: 1.0629 |
| Round 1, 60 s, version 2 | 7 leaves, 50 windows, 282 trees | 7 leaves, 50 windows: 1.0606; 7 leaves, 200 windows: 1.0627; 15 leaves, 50 windows: 1.0629; 15 leaves, 200 windows: 1.0627 |
| Round 1, 60 s, version 3 | 7 leaves, 200 windows, 499 trees | 7 leaves, 50 windows: 1.0644; 7 leaves, 200 windows: 1.0643; 15 leaves, 50 windows: 1.0674; 15 leaves, 200 windows: 1.0643 |
| Round 1, 60 s, version 4 | 7 leaves, 50 windows, 232 trees | 7 leaves, 50 windows: 1.0594; 7 leaves, 200 windows: 1.0610; 15 leaves, 50 windows: 1.0612; 15 leaves, 200 windows: 1.0610 |
| Round 2, 60 s, version 0 | 7 leaves, 50 windows, 881 trees | 7 leaves, 50 windows: 1.0803; 7 leaves, 200 windows: 1.0830; 15 leaves, 50 windows: 1.0824; 15 leaves, 200 windows: 1.0830 |
| Round 2, 60 s, version 1 | 7 leaves, 50 windows, 609 trees | 7 leaves, 50 windows: 1.0711; 7 leaves, 200 windows: 1.0720; 15 leaves, 50 windows: 1.0714; 15 leaves, 200 windows: 1.0721 |
| Round 2, 60 s, version 2 | 7 leaves, 50 windows, 406 trees | 7 leaves, 50 windows: 1.0695; 7 leaves, 200 windows: 1.0717; 15 leaves, 50 windows: 1.0703; 15 leaves, 200 windows: 1.0718 |
| Round 2, 60 s, version 3 | 7 leaves, 50 windows, 454 trees | 7 leaves, 50 windows: 1.0704; 7 leaves, 200 windows: 1.0719; 15 leaves, 50 windows: 1.0716; 15 leaves, 200 windows: 1.0719 |
| Round 2, 60 s, version 4 | 7 leaves, 50 windows, 364 trees | 7 leaves, 50 windows: 1.0697; 7 leaves, 200 windows: 1.0702; 15 leaves, 50 windows: 1.0703; 15 leaves, 200 windows: 1.0701 |
| Round 1, 10 s, version 0 | 7 leaves, 50 windows, 997 trees | 7 leaves, 50 windows: 1.0666; 7 leaves, 200 windows: 1.0731; 15 leaves, 50 windows: 1.0679; 15 leaves, 200 windows: 1.0729 |
| Round 1, 10 s, version 1 | 7 leaves, 50 windows, 686 trees | 7 leaves, 50 windows: 1.0460; 7 leaves, 200 windows: 1.0470; 15 leaves, 50 windows: 1.0463; 15 leaves, 200 windows: 1.0484 |
| Round 1, 10 s, version 2 | 7 leaves, 50 windows, 767 trees | 7 leaves, 50 windows: 1.0419; 7 leaves, 200 windows: 1.0420; 15 leaves, 50 windows: 1.0428; 15 leaves, 200 windows: 1.0429 |
| Round 1, 10 s, version 3 | 7 leaves, 50 windows, 448 trees | 7 leaves, 50 windows: 1.0483; 7 leaves, 200 windows: 1.0492; 15 leaves, 50 windows: 1.0503; 15 leaves, 200 windows: 1.0522 |
| Round 1, 10 s, version 4 | 7 leaves, 50 windows, 884 trees | 7 leaves, 50 windows: 1.0418; 7 leaves, 200 windows: 1.0418; 15 leaves, 50 windows: 1.0420; 15 leaves, 200 windows: 1.0423 |
| Round 2, 10 s, version 0 | 15 leaves, 50 windows, 52 trees | 7 leaves, 50 windows: 1.0958; 7 leaves, 200 windows: 1.0962; 15 leaves, 50 windows: 1.0953; 15 leaves, 200 windows: 1.0956 |
| Round 2, 10 s, version 1 | 7 leaves, 200 windows, 940 trees | 7 leaves, 50 windows: 1.0700; 7 leaves, 200 windows: 1.0690; 15 leaves, 50 windows: 1.0706; 15 leaves, 200 windows: 1.0695 |
| Round 2, 10 s, version 2 | 7 leaves, 200 windows, 840 trees | 7 leaves, 50 windows: 1.0644; 7 leaves, 200 windows: 1.0639; 15 leaves, 50 windows: 1.0642; 15 leaves, 200 windows: 1.0644 |
| Round 2, 10 s, version 3 | 7 leaves, 200 windows, 912 trees | 7 leaves, 50 windows: 1.0699; 7 leaves, 200 windows: 1.0683; 15 leaves, 50 windows: 1.0694; 15 leaves, 200 windows: 1.0685 |
| Round 2, 10 s, version 4 | 15 leaves, 200 windows, 516 trees | 7 leaves, 50 windows: 1.0633; 7 leaves, 200 windows: 1.0625; 15 leaves, 50 windows: 1.0629; 15 leaves, 200 windows: 1.0624 |
