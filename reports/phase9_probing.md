# Phase 9: probing of the frozen transformer, NQ

Written by `scripts/run_probing.py`. Do not edit by hand. The rules and the conclusions are in `reports/JOURNAL.md`.

- P0, V1, V3: logistic regressions of phase 6, versions 0, 1 and 3. LightGBM V4: LightGBM of phase 6, version 4.
- P1 = P0 + state vector. P2 = V3 + state vector. Control = P0 + vector of a transformer never trained.
- Test days: 2025-02-06, 2025-02-07. One week tests the method, it proves nothing about the market.
- Intervals: 95%, blocks of 15 minutes.

## Main test: 60 s, 09:30-16:00, 52 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | 1.58% | 0.79% | 1.18% [0.42%, 2.01%] | 1.18% [0.43%, 1.99%] | 0.01% [-0.03%, 0.04%] | 0.621 / 0.624 | none |
| V1 | 3.57% | 2.32% | 2.94% [1.82%, 4.14%] | 3.09% [1.99%, 4.26%] | -0.14% [-0.23%, -0.06%] | 0.681 / 0.655 | 0.498 / 0.486 |
| V3 | 3.77% | 2.99% | 3.38% [2.09%, 4.78%] | 3.50% [2.23%, 4.89%] | -0.12% [-0.22%, -0.03%] | 0.682 / 0.666 | 0.504 / 0.488 |
| LightGBM V4 | 3.10% | 1.75% | 2.42% [1.02%, 3.76%] | 2.66% [1.39%, 3.93%] | -0.24% [-0.69%, 0.15%] | 0.688 / 0.628 | 0.507 / 0.510 |
| P1 | 3.43% | 2.44% | 2.93% [1.60%, 4.28%] | 2.98% [1.66%, 4.32%] | -0.05% [-0.13%, 0.04%] | 0.678 / 0.648 | 0.505 / 0.503 |
| P2 | 3.84% | 2.63% | 3.23% [1.89%, 4.63%] | 3.40% [2.08%, 4.78%] | -0.17% [-0.29%, -0.05%] | 0.686 / 0.658 | 0.503 / 0.492 |
| Control | 2.89% | 1.64% | 2.26% [0.88%, 3.78%] | 2.25% [0.88%, 3.74%] | 0.02% [-0.09%, 0.13%] | 0.653 / 0.629 | 0.524 / 0.507 |

### Comparisons that decide

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| P1 against V3 | -0.34% | -0.55% | -0.45% [-1.10%, 0.20%] | -0.53% [-1.17%, 0.10%] | 0.08% [-0.01%, 0.18%] | not proven |

### Secondary questions

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| P1 against V1 | -0.14% | 0.12% | -0.01% [-0.59%, 0.56%] | -0.11% [-0.67%, 0.46%] | 0.10% [0.01%, 0.19%] | not proven |
| P2 against V3 | 0.07% | -0.36% | -0.15% [-0.60%, 0.30%] | -0.10% [-0.54%, 0.33%] | -0.04% [-0.11%, 0.03%] | not proven |
| P1 against Control | 0.54% | 0.80% | 0.67% [-0.01%, 1.42%] | 0.73% [0.08%, 1.45%] | -0.06% [-0.18%, 0.04%] | not proven |

### Trades

The two test days, one position at a time. Means in ticks. No latency.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1, top 1% | 1.2% | 376 | 48.1% | 1.35 | 3.89 | -2.55 | [-5.51, 0.96] |
| P1, top 2% | 2.2% | 580 | 48.8% | 0.76 | 3.81 | -3.05 | [-5.75, -0.33] |
| P1, top 5% | 5.4% | 906 | 48.8% | 0.90 | 3.72 | -2.82 | [-4.70, -0.86] |
| P2, top 1% | 1.1% | 325 | 48.9% | 0.22 | 4.10 | -3.88 | [-7.13, -0.93] |
| P2, top 2% | 2.2% | 526 | 46.8% | -1.25 | 3.93 | -5.19 | [-7.90, -2.49] |
| P2, top 5% | 5.8% | 867 | 45.0% | -1.31 | 3.81 | -5.12 | [-7.00, -3.20] |
| Control, top 1% | 0.6% | 183 | 49.7% | 0.45 | 3.22 | -2.78 | [-5.74, 0.20] |
| Control, top 2% | 1.3% | 322 | 49.4% | 1.51 | 3.24 | -1.73 | [-3.80, 0.38] |
| Control, top 5% | 3.7% | 652 | 49.5% | 1.12 | 3.43 | -2.31 | [-3.94, -0.66] |

## Second test: 10 s, 09:30-10:30, 8 blocks

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | 2.12% | 0.85% | 1.48% [0.45%, 2.51%] | 1.48% [0.44%, 2.51%] | 0.00% [-0.01%, 0.02%] | 0.596 / 0.600 | none |
| V1 | 6.08% | 3.48% | 4.78% [2.12%, 8.10%] | 4.76% [2.09%, 8.10%] | 0.02% [-0.08%, 0.12%] | 0.665 / 0.689 | 0.501 / 0.538 |
| V3 | 5.93% | 4.39% | 5.16% [3.04%, 7.89%] | 5.10% [2.94%, 7.89%] | 0.06% [-0.06%, 0.18%] | 0.676 / 0.695 | 0.506 / 0.544 |
| LightGBM V4 | 5.27% | 3.19% | 4.23% [2.05%, 6.92%] | 4.61% [2.57%, 7.15%] | -0.38% [-0.58%, -0.19%] | 0.702 / 0.693 | 0.503 / 0.476 |
| P1 | 5.98% | 3.25% | 4.62% [1.92%, 8.06%] | 4.68% [1.99%, 8.06%] | -0.07% [-0.19%, 0.04%] | 0.660 / 0.674 | 0.495 / 0.514 |
| P2 | 6.63% | 4.73% | 5.68% [3.03%, 9.09%] | 5.74% [3.10%, 9.12%] | -0.06% [-0.20%, 0.04%] | 0.679 / 0.695 | 0.498 / 0.522 |
| Control | 4.89% | 3.43% | 4.16% [1.90%, 6.66%] | 4.14% [1.84%, 6.70%] | 0.03% [-0.08%, 0.15%] | 0.638 / 0.657 | 0.509 / 0.539 |

### Comparisons that decide

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| P1 against V3 | 0.05% | -1.14% | -0.55% [-1.49%, 0.38%] | -0.42% [-1.34%, 0.45%] | -0.13% [-0.21%, -0.01%] | not proven |
| P1 against LightGBM V4 | 0.71% | 0.06% | 0.39% [-0.99%, 1.74%] | 0.07% [-1.29%, 1.41%] | 0.31% [0.09%, 0.55%] | not proven |

### Secondary questions

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| P1 against V1 | -0.10% | -0.24% | -0.17% [-0.67%, 0.31%] | -0.08% [-0.54%, 0.37%] | -0.09% [-0.16%, 0.02%] | not proven |
| P2 against V3 | 0.69% | 0.34% | 0.52% [-0.13%, 1.25%] | 0.64% [0.04%, 1.30%] | -0.12% [-0.19%, -0.04%] | not proven |
| P1 against Control | 1.09% | -0.18% | 0.45% [-0.69%, 1.78%] | 0.55% [-0.54%, 1.77%] | -0.09% [-0.20%, 0.03%] | not proven |

### Trades

The two test days, one position at a time. Means in ticks. No latency.

| Version | Real share of signals | Trades | Won | Before costs | Cost | After costs | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1, top 1% | 1.0% | 67 | 47.8% | 1.16 | 4.11 | -2.96 | [-7.34, -0.46] |
| P1, top 2% | 1.9% | 123 | 39.0% | -1.09 | 3.73 | -4.82 | [-7.86, -2.99] |
| P1, top 5% | 5.2% | 282 | 44.0% | -0.18 | 3.58 | -3.76 | [-5.89, -2.36] |
| P2, top 1% | 0.9% | 63 | 49.2% | 2.89 | 5.33 | -2.44 | [-4.85, -0.71] |
| P2, top 2% | 1.6% | 106 | 44.3% | 0.17 | 4.51 | -4.34 | [-7.54, -1.82] |
| P2, top 5% | 4.7% | 274 | 45.6% | 0.55 | 3.90 | -3.34 | [-4.71, -2.38] |
| Control, top 1% | 1.3% | 79 | 36.7% | -0.92 | 3.44 | -4.37 | [-6.93, -1.63] |
| Control, top 2% | 2.5% | 147 | 46.9% | 0.95 | 3.34 | -2.39 | [-3.25, -0.96] |
| Control, top 5% | 5.9% | 312 | 45.5% | 0.56 | 3.29 | -2.72 | [-3.67, -1.51] |

## Placebo: 60 s, 09:30-16:00

The labels of the training and validation days are moved by 2 hours, so there is no true link to learn. The test labels stay true. A difference seen here is noise: it says how large a false gain can be.

Skill against the naive model (0 = naive, below 0 = worse).

| Model | Round 1 | Round 2 | Both rounds | Size part | Direction part | AUC size | AUC direction |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | -0.16% | -0.02% | -0.09% [-0.21%, 0.03%] | -0.10% [-0.22%, 0.03%] | 0.01% [-0.03%, 0.04%] | 0.448 / 0.466 | none |
| V3 | -0.29% | -0.04% | -0.16% [-0.38%, 0.07%] | -0.17% [-0.40%, 0.06%] | 0.01% [-0.02%, 0.05%] | 0.453 / 0.464 | 0.509 / 0.502 |
| P1 | -0.30% | -0.14% | -0.22% [-0.52%, 0.10%] | -0.22% [-0.53%, 0.09%] | 0.00% [-0.03%, 0.04%] | 0.506 / 0.479 | 0.498 / 0.507 |

Skill added by the first model. Rule: at least 1%, interval above 0, and positive in each round.

| Models | Round 1 | Round 2 | Both rounds | Size part | Direction part | Rule |
|---|---:|---:|---:|---:|---:|---:|
| P1 against P0 | -0.14% | -0.12% | -0.13% [-0.32%, 0.07%] | -0.13% [-0.32%, 0.07%] | -0.00% [-0.01%, 0.01%] | not proven |
| P1 against V3 | -0.01% | -0.10% | -0.06% [-0.19%, 0.07%] | -0.05% [-0.19%, 0.08%] | -0.01% [-0.03%, 0.02%] | not proven |
| V3 against P0 | -0.13% | -0.02% | -0.07% [-0.18%, 0.04%] | -0.08% [-0.19%, 0.04%] | 0.00% [-0.02%, 0.03%] | not proven |

## Penalties

|  | Chosen | Log loss of each penalty on the validation day |
|---|---:|---:|
| Round 1, 60 s, P1 | 0.0001 | 0.0001: 1.0427; 0.001: 1.0429; 0.01: 1.0455; 0.1: 1.0625; 1.0: 1.0849 |
| Round 1, 60 s, P2 | 0.001 | 0.0001: 1.0382; 0.001: 1.0381; 0.01: 1.0395; 0.1: 1.0546; 1.0: 1.0799 |
| Round 1, 60 s, Control | 0.0001 | 0.0001: 1.0578; 0.001: 1.0581; 0.01: 1.0608; 0.1: 1.0674; 1.0: 1.0785 |
| Round 2, 60 s, P1 | 0.01 | 0.0001: 1.0734; 0.001: 1.0728; 0.01: 1.0702; 0.1: 1.0740; 1.0: 1.0831 |
| Round 2, 60 s, P2 | 0.01 | 0.0001: 1.0664; 0.001: 1.0661; 0.01: 1.0654; 0.1: 1.0713; 1.0: 1.0805 |
| Round 2, 60 s, Control | 0.001 | 0.0001: 1.0691; 0.001: 1.0689; 0.01: 1.0704; 0.1: 1.0748; 1.0: 1.0798 |
| Round 1, 10 s, P1 | 0.0001 | 0.0001: 1.0405; 0.001: 1.0407; 0.01: 1.0425; 0.1: 1.0583; 1.0: 1.0830 |
| Round 1, 10 s, P2 | 0.0001 | 0.0001: 1.0314; 0.001: 1.0314; 0.01: 1.0334; 0.1: 1.0502; 1.0: 1.0771 |
| Round 1, 10 s, Control | 0.0001 | 0.0001: 1.0565; 0.001: 1.0567; 0.01: 1.0600; 0.1: 1.0715; 1.0: 1.0857 |
| Round 2, 10 s, P1 | 0.01 | 0.0001: 1.0782; 0.001: 1.0777; 0.01: 1.0750; 0.1: 1.0786; 1.0: 1.0891 |
| Round 2, 10 s, P2 | 0.001 | 0.0001: 1.0634; 0.001: 1.0633; 0.01: 1.0644; 0.1: 1.0739; 1.0: 1.0861 |
| Round 2, 10 s, Control | 0.001 | 0.0001: 1.0836; 0.001: 1.0833; 0.01: 1.0846; 0.1: 1.0894; 1.0: 1.0923 |

Placebo:

|  | Chosen | Log loss of each penalty on the validation day |
|---|---:|---:|
| Round 1, 60 s, P0 | 1.0 | 0.0001: 1.0943; 0.001: 1.0943; 0.01: 1.0940; 0.1: 1.0929; 1.0: 1.0927 |
| Round 1, 60 s, V3 | 1.0 | 0.0001: 1.0970; 0.001: 1.0967; 0.01: 1.0956; 0.1: 1.0936; 1.0: 1.0928 |
| Round 1, 60 s, P1 | 1.0 | 0.0001: 1.0967; 0.001: 1.0966; 0.01: 1.0957; 0.1: 1.0933; 1.0: 1.0924 |
| Round 2, 60 s, P0 | 1.0 | 0.0001: 1.0879; 0.001: 1.0879; 0.01: 1.0879; 0.1: 1.0877; 1.0: 1.0874 |
| Round 2, 60 s, V3 | 1.0 | 0.0001: 1.0890; 0.001: 1.0890; 0.01: 1.0889; 0.1: 1.0885; 1.0: 1.0878 |
| Round 2, 60 s, P1 | 1.0 | 0.0001: 1.0911; 0.001: 1.0911; 0.01: 1.0908; 0.1: 1.0897; 1.0: 1.0882 |
