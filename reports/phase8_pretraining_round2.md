# Phase 8: pre-training on the next message

Written by `scripts/report_pretraining.py`. Do not edit by hand.

- Stream: NQ. Training: 2025-02-03, 2025-02-04, 2025-02-05. Validation: 2025-02-06. The test day is not read.
- Loss in bits per message: lower is better.
- Reference: `previous message, chained`, on the same messages.
- The validation day chooses the stop and the size, so its loss is a little too good.
- A good loss on the next message does not show that the price can be predicted.

## Choice of the size

Only one size is trained: no choice yet.

## Model `medium`, 5.6 M parameters

Best model: step 29,930. Messages measured: 12,255,789.

### Rules of the journal

| Rule | Transformer | Reference | Reached |
|---|---:|---:|---:|
| At least 0.3 bit below, every message | 5.868 | 8.129 | yes |
| At least 0.3 bit below, first message of each event | 6.300 | 8.658 | yes |
| Below, 18:00-03:00 | 6.111 | 8.810 | yes |
| Below, 03:00-08:30 | 6.142 | 8.655 | yes |
| Below, 08:30-09:30 | 5.980 | 8.212 | yes |
| Below, 09:30-10:30 | 5.782 | 7.830 | yes |
| Below, 10:30-16:00 | 5.762 | 7.976 | yes |
| Below, 16:00-17:00 | 6.552 | 9.246 | yes |

### Training

`Training` = mean loss of the steps since the last measure, with all the lengths of past. So it is not exactly comparable with the validation.

| Passes | Steps | Training | Validation | Validation, first of event | Minutes |  |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 1,496 | 8.349 | 6.841 | 7.328 | 6.8 | best so far |
| 1.0 | 2,993 | 6.698 | 6.447 | 6.913 | 7.0 | best so far |
| 1.5 | 4,489 | 6.466 | 6.300 | 6.758 | 6.9 | best so far |
| 2.0 | 5,986 | 6.355 | 6.215 | 6.669 | 6.9 | best so far |
| 2.5 | 7,482 | 6.268 | 6.152 | 6.602 | 6.9 | best so far |
| 3.0 | 8,979 | 6.223 | 6.104 | 6.550 | 7.0 | best so far |
| 3.5 | 10,475 | 6.160 | 6.069 | 6.514 | 7.0 | best so far |
| 4.0 | 11,972 | 6.138 | 6.034 | 6.476 | 7.0 | best so far |
| 4.5 | 13,468 | 6.088 | 6.011 | 6.451 | 7.0 | best so far |
| 5.0 | 14,965 | 6.069 | 5.986 | 6.425 | 6.9 | best so far |
| 5.5 | 16,461 | 6.025 | 5.966 | 6.403 | 6.9 | best so far |
| 6.0 | 17,958 | 6.019 | 5.945 | 6.382 | 6.9 | best so far |
| 6.5 | 19,454 | 5.982 | 5.934 | 6.370 | 7.1 | best so far |
| 7.0 | 20,951 | 5.970 | 5.915 | 6.350 | 7.0 | best so far |
| 7.5 | 22,447 | 5.936 | 5.905 | 6.340 | 6.9 | best so far |
| 8.0 | 23,944 | 5.939 | 5.891 | 6.325 | 7.0 | best so far |
| 8.5 | 25,440 | 5.913 | 5.882 | 6.315 | 7.0 | best so far |
| 9.0 | 26,937 | 5.909 | 5.875 | 6.308 | 7.1 | best so far |
| 9.5 | 28,433 | 5.892 | 5.876 | 6.309 | 7.1 |  |
| 10.0 | 29,930 | 5.895 | 5.868 | 6.300 | 7.0 | best so far |

### By field, every message

| Field | Transformer | Reference | Gain |
|---|---:|---:|---:|
| action | 1.271 | 1.551 | 0.280 |
| side | 0.592 | 0.820 | 0.228 |
| distance | 1.412 | 2.254 | 0.842 |
| new_distance | 0.206 | 0.408 | 0.202 |
| size | 0.098 | 0.190 | 0.093 |
| market_gap_ns | 2.290 | 2.905 | 0.615 |
| Sum | 5.868 | 8.129 | 2.260 |

### By field, first message of each event

| Field | Transformer | Reference | Gain |
|---|---:|---:|---:|
| action | 1.367 | 1.624 | 0.257 |
| side | 0.642 | 0.884 | 0.241 |
| distance | 1.531 | 2.432 | 0.901 |
| new_distance | 0.223 | 0.442 | 0.218 |
| size | 0.096 | 0.186 | 0.091 |
| market_gap_ns | 2.441 | 3.090 | 0.649 |
| Sum | 6.300 | 8.658 | 2.358 |

### By part of the day

| Part of the day | Messages | Transformer | Reference | Transformer, first of event | Reference, first of event |
|---|---:|---:|---:|---:|---:|
| 18:00-03:00 | 853,027 | 6.111 | 8.810 | 6.516 | 9.331 |
| 03:00-08:30 | 1,222,196 | 6.142 | 8.655 | 6.574 | 9.204 |
| 08:30-09:30 | 367,169 | 5.980 | 8.212 | 6.504 | 8.850 |
| 09:30-10:30 | 2,786,452 | 5.782 | 7.830 | 6.207 | 8.334 |
| 10:30-16:00 | 6,512,977 | 5.762 | 7.976 | 6.180 | 8.485 |
| 16:00-17:00 | 512,806 | 6.552 | 9.246 | 7.217 | 10.098 |

### By length of the past

If the loss stops falling, the older messages do not help to predict the next one.

| Messages already read | Loss |
|---|---:|
| 1 to 1 | 7.752 |
| 2 to 2 | 7.250 |
| 3 to 5 | 6.938 |
| 6 to 10 | 6.592 |
| 11 to 20 | 6.337 |
| 21 to 50 | 6.126 |
| 51 to 100 | 6.000 |
| 101 to 200 | 5.932 |
| 201 to 500 | 5.893 |
| 501 to 1,000 | 5.874 |
| 1,001 to 1,500 | 5.867 |
| 1,501 to 2,048 | 5.869 |
