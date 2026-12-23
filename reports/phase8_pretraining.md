# Phase 8: pre-training on the next message

Written by `scripts/report_pretraining.py`. Do not edit by hand.

- Stream: NQ. Training: 2025-02-03, 2025-02-04. Validation: 2025-02-05. The test day is not read.
- Loss in bits per message: lower is better.
- Reference: `previous message, chained`, on the same messages.
- The validation day chooses the stop and the size, so its loss is a little too good.
- A good loss on the next message does not show that the price can be predicted.

## Choice of the size

Only one size is trained: no choice yet.

## Model `small`, 2.4 M parameters

Best model: step 22,020. Messages measured: 12,969,180.

### Rules of the journal

| Rule | Transformer | Reference | Reached |
|---|---:|---:|---:|
| At least 0.3 bit below, every message | 6.159 | 8.090 | yes |
| At least 0.3 bit below, first message of each event | 6.643 | 8.651 | yes |
| Below, 18:00-03:00 | 6.588 | 8.849 | yes |
| Below, 03:00-08:30 | 6.567 | 8.640 | yes |
| Below, 08:30-09:30 | 6.503 | 8.507 | yes |
| Below, 09:30-10:30 | 6.151 | 7.931 | yes |
| Below, 10:30-16:00 | 5.940 | 7.829 | yes |
| Below, 16:00-17:00 | 6.416 | 8.562 | yes |

### Training

`Training` = mean loss of the steps since the last measure, with all the lengths of past. So it is not exactly comparable with the validation.

| Passes | Steps | Training | Validation | Validation, first of event | Minutes |  |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 1,101 | 9.052 | 7.279 | 7.819 | 2.6 | best so far |
| 1.0 | 2,202 | 7.068 | 6.779 | 7.294 | 2.6 | best so far |
| 1.5 | 3,303 | 6.783 | 6.620 | 7.128 | 2.6 | best so far |
| 2.0 | 4,404 | 6.659 | 6.516 | 7.019 | 2.7 | best so far |
| 2.5 | 5,505 | 6.569 | 6.435 | 6.934 | 2.8 | best so far |
| 3.0 | 6,606 | 6.511 | 6.389 | 6.886 | 2.7 | best so far |
| 3.5 | 7,707 | 6.459 | 6.366 | 6.862 | 2.7 | best so far |
| 4.0 | 8,808 | 6.424 | 6.328 | 6.821 | 2.7 | best so far |
| 4.5 | 9,909 | 6.383 | 6.303 | 6.794 | 2.7 | best so far |
| 5.0 | 11,010 | 6.363 | 6.279 | 6.770 | 2.7 | best so far |
| 5.5 | 12,111 | 6.329 | 6.256 | 6.745 | 2.8 | best so far |
| 6.0 | 13,212 | 6.310 | 6.238 | 6.726 | 2.8 | best so far |
| 6.5 | 14,313 | 6.284 | 6.218 | 6.705 | 2.8 | best so far |
| 7.0 | 15,414 | 6.269 | 6.205 | 6.691 | 2.9 | best so far |
| 7.5 | 16,515 | 6.248 | 6.195 | 6.681 | 2.9 | best so far |
| 8.0 | 17,616 | 6.236 | 6.181 | 6.665 | 2.8 | best so far |
| 8.5 | 18,717 | 6.221 | 6.175 | 6.659 | 2.8 | best so far |
| 9.0 | 19,818 | 6.216 | 6.165 | 6.649 | 2.8 | best so far |
| 9.5 | 20,919 | 6.205 | 6.162 | 6.646 | 2.8 | best so far |
| 10.0 | 22,020 | 6.200 | 6.159 | 6.643 | 2.8 | best so far |

### By field, every message

| Field | Transformer | Reference | Gain |
|---|---:|---:|---:|
| action | 1.287 | 1.535 | 0.249 |
| side | 0.623 | 0.817 | 0.194 |
| distance | 1.559 | 2.247 | 0.688 |
| new_distance | 0.217 | 0.373 | 0.157 |
| size | 0.115 | 0.195 | 0.081 |
| market_gap_ns | 2.360 | 2.922 | 0.562 |
| Sum | 6.159 | 8.090 | 1.931 |

### By field, first message of each event

| Field | Transformer | Reference | Gain |
|---|---:|---:|---:|
| action | 1.390 | 1.611 | 0.221 |
| side | 0.680 | 0.885 | 0.206 |
| distance | 1.700 | 2.437 | 0.738 |
| new_distance | 0.237 | 0.406 | 0.170 |
| size | 0.111 | 0.189 | 0.078 |
| market_gap_ns | 2.525 | 3.122 | 0.597 |
| Sum | 6.643 | 8.651 | 2.008 |

### By part of the day

| Part of the day | Messages | Transformer | Reference | Transformer, first of event | Reference, first of event |
|---|---:|---:|---:|---:|---:|
| 18:00-03:00 | 1,364,358 | 6.588 | 8.849 | 7.006 | 9.352 |
| 03:00-08:30 | 1,500,434 | 6.567 | 8.640 | 7.050 | 9.204 |
| 08:30-09:30 | 352,765 | 6.503 | 8.507 | 7.155 | 9.266 |
| 09:30-10:30 | 3,249,518 | 6.151 | 7.931 | 6.623 | 8.474 |
| 10:30-16:00 | 6,222,262 | 5.940 | 7.829 | 6.414 | 8.376 |
| 16:00-17:00 | 278,482 | 6.416 | 8.562 | 7.385 | 9.696 |

### By length of the past

If the loss stops falling, the older messages do not help to predict the next one.

| Messages already read | Loss |
|---|---:|
| 1 to 1 | 7.856 |
| 2 to 2 | 7.268 |
| 3 to 5 | 6.986 |
| 6 to 10 | 6.723 |
| 11 to 20 | 6.523 |
| 21 to 50 | 6.333 |
| 51 to 100 | 6.249 |
| 101 to 200 | 6.210 |
| 201 to 500 | 6.176 |
| 501 to 1,000 | 6.161 |
| 1,001 to 1,500 | 6.156 |
| 1,501 to 2,048 | 6.160 |
