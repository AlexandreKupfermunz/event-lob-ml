# Pre-training with the 10 levels of the book

Written by `scripts/report_book_pretraining.py`. Do not edit by hand. The rules are in the journal (2026-12-27).

- Stream: NQ. Same sessions, seed, passes and blocks for the two models. Only the book is different.
- Bits per message, every message of each validation day: lower is better. The final test is not read.
- One seed. A good loss on the next message does not show that the price can be predicted.

## Result

The book wins +0.041 bit, and 0.05 are needed. **The rule is not reached.**

| Day | Without | With | Gain | First of event, without | First of event, with | First of event, gain |
|---|---:|---:|---:|---:|---:|---:|
| 2026-04-20 | 6.038 | 6.021 | +0.017 | 6.409 | 6.392 | +0.017 |
| 2026-04-21 | 6.115 | 6.098 | +0.017 | 6.530 | 6.514 | +0.016 |
| 2026-04-22 | 5.934 | 5.912 | +0.022 | 6.346 | 6.324 | +0.022 |
| 2026-04-23 | 6.265 | 6.237 | +0.028 | 6.661 | 6.633 | +0.028 |
| 2026-04-24 | 6.134 | 6.109 | +0.026 | 6.503 | 6.478 | +0.026 |
| 2026-06-08 | 6.355 | 6.312 | +0.043 | 6.730 | 6.686 | +0.044 |
| 2026-06-09 | 6.416 | 6.380 | +0.035 | 6.824 | 6.789 | +0.036 |
| 2026-06-10 | 6.099 | 6.025 | +0.074 | 6.459 | 6.383 | +0.076 |
| 2026-06-11 | 6.150 | 6.072 | +0.078 | 6.503 | 6.422 | +0.080 |
| 2026-06-12 | 6.541 | 6.475 | +0.066 | 6.894 | 6.827 | +0.066 |
| Mean of the days | 6.205 | 6.164 | +0.041 | 6.586 | 6.545 | +0.041 |

## By field

| Field | Without | With | Gain |
|---|---:|---:|---:|
| action | 1.248 | 1.245 | +0.003 |
| side | 0.641 | 0.639 | +0.002 |
| distance | 1.538 | 1.508 | +0.030 |
| new_distance | 0.235 | 0.236 | -0.002 |
| size | 0.081 | 0.078 | +0.003 |
| market_gap_ns | 2.463 | 2.459 | +0.004 |

## By part of the day

| New York time | Without | With | Gain |
|---|---:|---:|---:|
| 18:00-03:00 | 6.300 | 6.248 | +0.052 |
| 03:00-08:30 | 6.308 | 6.257 | +0.051 |
| 08:30-09:30 | 6.308 | 6.260 | +0.048 |
| 09:30-10:30 | 6.242 | 6.208 | +0.033 |
| 10:30-16:00 | 6.139 | 6.100 | +0.038 |
| 16:00-17:00 | 6.338 | 6.304 | +0.034 |

## Training with the book

`Validation` = the fixed sample of blocks.

| Passes | Steps | Training | Validation | Validation, first of event | Minutes |  |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 5,797 | 6.794 | 6.653 | 7.051 | 25.1 | best so far |
| 0.2 | 11,594 | 6.034 | 6.474 | 6.869 | 25.1 | best so far |
| 0.4 | 17,391 | 5.915 | 6.414 | 6.805 | 25.0 | best so far |
| 0.5 | 23,189 | 5.848 | 6.364 | 6.753 | 24.9 | best so far |
| 0.6 | 28,986 | 5.803 | 6.330 | 6.718 | 24.9 | best so far |
| 0.7 | 34,783 | 5.768 | 6.295 | 6.681 | 24.9 | best so far |
| 0.9 | 40,580 | 5.738 | 6.268 | 6.652 | 24.9 | best so far |
| 1.0 | 46,378 | 5.710 | 6.260 | 6.644 | 24.9 | best so far |
| 1.1 | 52,175 | 5.686 | 6.240 | 6.623 | 24.9 | best so far |
| 1.2 | 57,972 | 5.666 | 6.223 | 6.605 | 24.9 | best so far |
| 1.4 | 63,769 | 5.649 | 6.199 | 6.580 | 24.9 | best so far |
| 1.5 | 69,566 | 5.634 | 6.194 | 6.574 | 24.9 | best so far |
| 1.6 | 75,363 | 5.619 | 6.182 | 6.562 | 24.9 | best so far |
| 1.7 | 81,160 | 5.609 | 6.173 | 6.552 | 24.9 | best so far |
| 1.9 | 86,957 | 5.602 | 6.164 | 6.543 | 24.9 | best so far |
| 2.0 | 92,755 | 5.596 | 6.160 | 6.539 | 24.9 | best so far |
