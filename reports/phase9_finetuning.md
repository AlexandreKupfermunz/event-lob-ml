# Phase 9: fine-tuning of the transformer, NQ

Written by `scripts/report_finetuning.py`. Do not edit by hand. The rules and the conclusions are in `reports/JOURNAL.md`.

- P0, V1, V3: logistic regressions of phase 6. P1: frozen transformer (probing).
- Fine-tuned: all the weights learn the barriers. Control: the same training from random weights.
- Test days: 2025-02-06, 2025-02-07. They have been read several times: a success must be confirmed on new weeks.
- Intervals: 95%, blocks of 15 minutes.

## Main test: 10 s, 09:30-16:00, 52 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | 1.91% | 0.64% | 1.27% [0.49%, 2.07%] | 1.27% [0.49%, 2.06%] | -0.00% [-0.01%, 0.01%] | 0.617 / 0.595 | none |
| V1 | 5.63% | 3.73% | 4.68% [3.43%, 5.97%] | 4.65% [3.41%, 5.93%] | 0.04% [-0.01%, 0.08%] | 0.707 / 0.671 | 0.518 / 0.523 |
| V3 | 6.07% | 4.13% | 5.10% [3.83%, 6.49%] | 5.06% [3.80%, 6.44%] | 0.04% [-0.01%, 0.09%] | 0.712 / 0.676 | 0.517 / 0.527 |
| P1 | 5.58% | 3.46% | 4.52% [3.13%, 5.95%] | 4.51% [3.13%, 5.94%] | 0.01% [-0.04%, 0.06%] | 0.701 / 0.660 | 0.508 / 0.526 |
| Fine-tuned | 5.41% | 3.45% | 4.43% [3.20%, 5.78%] | 4.43% [3.21%, 5.79%] | -0.00% [-0.05%, 0.05%] | 0.703 / 0.664 | 0.517 / 0.513 |
| Control | 2.86% | 2.14% | 2.50% [1.11%, 3.96%] | 2.54% [1.15%, 4.01%] | -0.04% [-0.08%, -0.01%] | 0.643 / 0.626 | 0.515 / 0.505 |

### Comparison that decides

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned against V3 | -0.66% | -0.68% | -0.67% [-1.18%, -0.20%] | -0.63% [-1.11%, -0.17%] | -0.05% [-0.11%, 0.02%] | not proven |

### Secondary questions

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned against P1 | -0.17% | -0.01% | -0.09% [-0.57%, 0.39%] | -0.08% [-0.56%, 0.39%] | -0.01% [-0.06%, 0.04%] | not proven |
| Fine-tuned against Control | 2.55% | 1.32% | 1.93% [1.24%, 2.88%] | 1.89% [1.20%, 2.85%] | 0.04% [-0.01%, 0.09%] | **rule reached** |

### Trades

The two test days, one position at a time. Means in ticks. No latency.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1, top 1% | 1.0% | 436 | 46.8% | 0.78 | 3.60 | -2.82 | [-3.83, -1.85] |
| P1, top 2% | 1.9% | 800 | 45.6% | 0.87 | 3.56 | -2.69 | [-3.42, -1.96] |
| P1, top 5% | 4.6% | 1,712 | 45.3% | 0.48 | 3.51 | -3.03 | [-3.67, -2.45] |
| Fine-tuned, top 1% | 0.7% | 306 | 49.0% | 1.12 | 3.39 | -2.27 | [-3.73, -0.87] |
| Fine-tuned, top 2% | 1.5% | 630 | 45.6% | 0.13 | 3.41 | -3.29 | [-4.31, -2.44] |
| Fine-tuned, top 5% | 3.7% | 1,387 | 45.3% | 0.10 | 3.43 | -3.34 | [-4.04, -2.73] |
| Control, top 1% | 1.9% | 362 | 48.6% | 0.53 | 4.91 | -4.38 | [-8.02, -1.53] |
| Control, top 2% | 3.3% | 546 | 43.6% | 0.03 | 4.39 | -4.36 | [-6.57, -2.82] |
| Control, top 5% | 8.8% | 1,210 | 42.6% | -0.24 | 3.80 | -4.04 | [-5.18, -3.16] |

## Second test: 60 s, 09:30-16:00, 52 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | 1.58% | 0.79% | 1.18% [0.42%, 2.01%] | 1.18% [0.43%, 1.99%] | 0.01% [-0.03%, 0.04%] | 0.621 / 0.624 | none |
| V1 | 3.57% | 2.32% | 2.94% [1.82%, 4.14%] | 3.09% [1.99%, 4.26%] | -0.14% [-0.23%, -0.06%] | 0.681 / 0.655 | 0.498 / 0.486 |
| V3 | 3.77% | 2.99% | 3.38% [2.09%, 4.78%] | 3.50% [2.23%, 4.89%] | -0.12% [-0.22%, -0.03%] | 0.682 / 0.666 | 0.504 / 0.488 |
| P1 | 3.43% | 2.44% | 2.93% [1.60%, 4.28%] | 2.98% [1.66%, 4.32%] | -0.05% [-0.13%, 0.04%] | 0.678 / 0.648 | 0.505 / 0.503 |
| Fine-tuned | 3.48% | 1.61% | 2.54% [1.30%, 3.85%] | 2.65% [1.41%, 3.97%] | -0.12% [-0.21%, -0.01%] | 0.673 / 0.636 | 0.505 / 0.504 |
| Control | 2.63% | 1.74% | 2.18% [0.84%, 3.68%] | 2.18% [0.85%, 3.66%] | -0.00% [-0.10%, 0.10%] | 0.650 / 0.625 | 0.518 / 0.489 |

### Comparison that decides

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned against V3 | -0.29% | -1.38% | -0.84% [-1.63%, -0.10%] | -0.85% [-1.61%, -0.13%] | 0.01% [-0.12%, 0.15%] | not proven |

### Secondary questions

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned against P1 | 0.05% | -0.83% | -0.39% [-0.98%, 0.16%] | -0.32% [-0.88%, 0.21%] | -0.07% [-0.19%, 0.05%] | not proven |
| Fine-tuned against Control | 0.85% | -0.14% | 0.35% [-0.41%, 1.20%] | 0.47% [-0.26%, 1.29%] | -0.12% [-0.26%, 0.03%] | not proven |

### Trades

The two test days, one position at a time. Means in ticks. No latency.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1, top 1% | 1.2% | 376 | 48.1% | 1.35 | 3.89 | -2.55 | [-5.51, 0.96] |
| P1, top 2% | 2.2% | 580 | 48.8% | 0.76 | 3.81 | -3.05 | [-5.75, -0.33] |
| P1, top 5% | 5.4% | 906 | 48.8% | 0.90 | 3.72 | -2.82 | [-4.70, -0.86] |
| Fine-tuned, top 1% | 2.0% | 405 | 49.6% | 0.54 | 4.07 | -3.52 | [-7.09, -0.15] |
| Fine-tuned, top 2% | 3.5% | 659 | 48.4% | 0.33 | 3.91 | -3.59 | [-6.01, -1.28] |
| Fine-tuned, top 5% | 7.2% | 984 | 49.7% | 1.15 | 3.84 | -2.69 | [-4.32, -1.08] |
| Control, top 1% | 0.1% | 16 | 56.2% | 2.22 | 4.84 | -2.62 | [-27.00, 7.00] |
| Control, top 2% | 0.1% | 30 | 46.7% | -1.27 | 3.97 | -5.23 | [-20.17, -1.41] |
| Control, top 5% | 0.8% | 96 | 51.0% | -0.28 | 4.11 | -4.40 | [-8.54, -0.32] |

## Step of the kept weights

Chosen on the validation day.

|  | Step |
|---|---:|
| Round 1, 10 s, Fine-tuned | 2,566 |
| Round 1, 10 s, Control | 2,566 |
| Round 2, 10 s, Fine-tuned | 2,310 |
| Round 2, 10 s, Control | 3,080 |
| Round 1, 60 s, Fine-tuned | 2,566 |
| Round 1, 60 s, Control | 2,566 |
| Round 2, 60 s, Fine-tuned | 1,540 |
| Round 2, 60 s, Control | 3,080 |
