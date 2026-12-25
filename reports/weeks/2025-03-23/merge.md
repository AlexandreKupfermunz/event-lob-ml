# Merged stream report: NQM5 + ESM5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-03-24 | 2025-03-25 | 2025-03-26 | 2025-03-27 | 2025-03-28 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQM5 | 12,673,871 | 12,279,557 | 17,119,460 | 21,137,333 | 21,011,712 | 84,221,933 |
| Rows ESM5 | 9,037,609 | 7,972,598 | 11,204,438 | 15,828,165 | 16,468,682 | 60,511,492 |
| Rows written | 21,711,480 | 20,252,155 | 28,323,898 | 36,965,498 | 37,480,394 | 144,733,425 |
| Snapshot rows removed | 19,819 | 13,092 | 13,455 | 12,335 | 12,085 | 70,786 |
| Same ts_recv in both markets | 1 | 0 | 2 | 1 | 3 | 7 |
| Market changes inside an event | 64,425 | 56,208 | 82,692 | 100,255 | 112,027 | 415,607 |
| Rows with no NQ state yet | 68 | 2 | 2 | 5 | 2 | 79 |
| Rows with no ES state yet | 5 | 1 | 6 | 21 | 3 | 36 |
| Size (MB) | 327 | 303 | 433 | 566 | 569 | 2,198 |

## Checks on every row (0 expected)

|  | 2025-03-24 | 2025-03-25 | 2025-03-26 | 2025-03-27 | 2025-03-28 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
