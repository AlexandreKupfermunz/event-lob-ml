# Pre-training on several weeks

Written by `scripts/report_week_pretraining.py`. Do not edit by hand.

- Stream: NQ. Training: 45 sessions. Validation: 10 days. The final test is not read.
- Bits per message, every message of each day: lower is better.
- The validation days choose the kept model and the number of passes, so their loss is a little too good.
- A good loss on the next message does not show that the price can be predicted.

## Number of passes

4 passes win 0.045 bit against 2, and 0.05 are needed. **Number of passes kept: 2.**

## Loss of each day

| Day | nq_2passes | nq_4passes | nq_2passes, first of event | nq_4passes, first of event |
|---|---:|---:|---:|---:|
| 2026-04-20 | 6.038 | 6.004 | 6.409 | 6.373 |
| 2026-04-21 | 6.115 | 6.079 | 6.530 | 6.491 |
| 2026-04-22 | 5.934 | 5.887 | 6.346 | 6.295 |
| 2026-04-23 | 6.265 | 6.212 | 6.661 | 6.604 |
| 2026-04-24 | 6.134 | 6.084 | 6.503 | 6.450 |
| 2026-06-08 | 6.355 | 6.325 | 6.730 | 6.698 |
| 2026-06-09 | 6.416 | 6.387 | 6.824 | 6.794 |
| 2026-06-10 | 6.099 | 6.044 | 6.459 | 6.402 |
| 2026-06-11 | 6.150 | 6.097 | 6.503 | 6.447 |
| 2026-06-12 | 6.541 | 6.481 | 6.894 | 6.828 |
| Mean of the days | 6.205 | 6.160 | 6.586 | 6.538 |

## Training of `nq_2passes`

`Validation` = the fixed sample of blocks. Kept model: step 92,755.

| Passes | Steps | Training | Validation | Validation, first of event | Minutes |  |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 5,797 | 6.810 | 6.691 | 7.091 | 24.7 | best so far |
| 0.2 | 11,594 | 6.063 | 6.517 | 6.912 | 24.8 | best so far |
| 0.4 | 17,391 | 5.946 | 6.444 | 6.836 | 24.8 | best so far |
| 0.5 | 23,189 | 5.880 | 6.396 | 6.786 | 24.4 | best so far |
| 0.6 | 28,986 | 5.836 | 6.362 | 6.750 | 24.4 | best so far |
| 0.7 | 34,783 | 5.802 | 6.336 | 6.722 | 24.4 | best so far |
| 0.9 | 40,580 | 5.773 | 6.306 | 6.691 | 24.4 | best so far |
| 1.0 | 46,378 | 5.747 | 6.291 | 6.675 | 24.8 | best so far |
| 1.1 | 52,175 | 5.723 | 6.279 | 6.663 | 24.8 | best so far |
| 1.2 | 57,972 | 5.703 | 6.258 | 6.640 | 24.6 | best so far |
| 1.4 | 63,769 | 5.687 | 6.238 | 6.619 | 24.7 | best so far |
| 1.5 | 69,566 | 5.672 | 6.235 | 6.616 | 24.5 | best so far |
| 1.6 | 75,363 | 5.658 | 6.219 | 6.598 | 24.5 | best so far |
| 1.7 | 81,160 | 5.648 | 6.214 | 6.594 | 24.5 | best so far |
| 1.9 | 86,957 | 5.642 | 6.201 | 6.580 | 24.5 | best so far |
| 2.0 | 92,755 | 5.636 | 6.201 | 6.580 | 25.9 | best so far |

## Training of `nq_4passes`

`Validation` = the fixed sample of blocks. Kept model: step 173,914.

| Passes | Steps | Training | Validation | Validation, first of event | Minutes |  |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 5,797 | 6.819 | 6.695 | 7.097 | 25.0 | best so far |
| 0.2 | 11,594 | 6.075 | 6.532 | 6.928 | 24.9 | best so far |
| 0.4 | 17,391 | 5.957 | 6.464 | 6.857 | 24.9 | best so far |
| 0.5 | 23,189 | 5.891 | 6.415 | 6.806 | 24.7 | best so far |
| 0.6 | 28,986 | 5.848 | 6.380 | 6.769 | 24.5 | best so far |
| 0.7 | 34,783 | 5.816 | 6.346 | 6.733 | 24.5 | best so far |
| 0.9 | 40,580 | 5.791 | 6.332 | 6.718 | 24.5 | best so far |
| 1.0 | 46,378 | 5.768 | 6.325 | 6.711 | 24.5 | best so far |
| 1.1 | 52,175 | 5.750 | 6.310 | 6.695 | 24.5 | best so far |
| 1.2 | 57,972 | 5.733 | 6.305 | 6.690 | 24.5 | best so far |
| 1.4 | 63,769 | 5.720 | 6.277 | 6.660 | 24.5 | best so far |
| 1.5 | 69,566 | 5.709 | 6.269 | 6.652 | 24.5 | best so far |
| 1.6 | 75,363 | 5.695 | 6.256 | 6.638 | 24.5 | best so far |
| 1.7 | 81,160 | 5.685 | 6.253 | 6.635 | 24.5 | best so far |
| 1.9 | 86,957 | 5.677 | 6.249 | 6.631 | 24.5 | best so far |
| 2.0 | 92,755 | 5.666 | 6.231 | 6.611 | 24.5 | best so far |
| 2.1 | 98,552 | 5.654 | 6.229 | 6.610 | 24.5 | best so far |
| 2.2 | 104,349 | 5.645 | 6.213 | 6.593 | 24.5 | best so far |
| 2.4 | 110,146 | 5.637 | 6.207 | 6.586 | 24.5 | best so far |
| 2.5 | 115,943 | 5.629 | 6.202 | 6.580 | 24.5 | best so far |
| 2.6 | 121,740 | 5.622 | 6.189 | 6.567 | 24.5 | best so far |
| 2.7 | 127,537 | 5.614 | 6.193 | 6.572 | 24.5 |  |
| 2.9 | 133,334 | 5.609 | 6.190 | 6.569 | 24.5 |  |
| 3.0 | 139,132 | 5.600 | 6.182 | 6.559 | 24.5 | best so far |
| 3.1 | 144,929 | 5.592 | 6.179 | 6.557 | 24.5 | best so far |
| 3.2 | 150,726 | 5.585 | 6.168 | 6.545 | 24.5 | best so far |
| 3.4 | 156,523 | 5.581 | 6.166 | 6.543 | 24.5 | best so far |
| 3.5 | 162,320 | 5.578 | 6.167 | 6.544 | 24.5 |  |
| 3.6 | 168,117 | 5.575 | 6.162 | 6.539 | 24.5 | best so far |
| 3.7 | 173,914 | 5.572 | 6.156 | 6.533 | 24.5 | best so far |
| 3.9 | 179,711 | 5.571 | 6.159 | 6.535 | 24.5 |  |
| 4.0 | 185,509 | 5.568 | 6.156 | 6.533 | 24.5 |  |
