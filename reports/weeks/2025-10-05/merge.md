# Merged stream report: NQZ5 + ESZ5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-10-06 | 2025-10-07 | 2025-10-08 | 2025-10-09 | 2025-10-10 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQZ5 | 12,940,713 | 14,966,674 | 10,762,701 | 15,070,004 | 27,653,973 | 81,394,065 |
| Rows ESZ5 | 9,586,213 | 11,449,105 | 7,195,398 | 10,276,228 | 19,777,392 | 58,284,336 |
| Rows written | 22,526,926 | 26,415,779 | 17,958,099 | 25,346,232 | 47,431,365 | 139,678,401 |
| Snapshot rows removed | 20,068 | 13,105 | 12,868 | 13,358 | 12,751 | 72,150 |
| Same ts_recv in both markets | 1 | 2 | 3 | 4 | 4 | 14 |
| Market changes inside an event | 56,210 | 73,827 | 48,866 | 68,803 | 139,559 | 387,265 |
| Rows with no NQ state yet | 48 | 18 | 50 | 22 | 44 | 182 |
| Rows with no ES state yet | 55 | 1 | 57 | 19 | 2 | 134 |
| Size (MB) | 337 | 389 | 266 | 379 | 706 | 2,077 |

## Checks on every row (0 expected)

|  | 2025-10-06 | 2025-10-07 | 2025-10-08 | 2025-10-09 | 2025-10-10 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
