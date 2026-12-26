# Merged stream report: NQH5 + ESH5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-02-03 | 2025-02-04 | 2025-02-05 | 2025-02-06 | 2025-02-07 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQH5 | 21,686,576 | 14,401,394 | 12,969,180 | 12,255,789 | 17,779,312 | 79,092,251 |
| Rows ESH5 | 17,848,657 | 11,278,366 | 10,268,180 | 8,852,836 | 13,758,692 | 62,006,731 |
| Rows written | 39,535,233 | 25,679,760 | 23,237,360 | 21,108,625 | 31,538,004 | 141,098,982 |
| Snapshot rows removed | 17,406 | 11,259 | 11,702 | 12,618 | 12,693 | 65,678 |
| Same ts_recv in both markets | 1 | 1 | 1 | 0 | 2 | 5 |
| Market changes inside an event | 119,996 | 71,543 | 69,253 | 59,649 | 97,784 | 418,225 |
| Rows with no NQ state yet | 9 | 17 | 38 | 70 | 1 | 135 |
| Rows with no ES state yet | 3 | 6 | 44 | 1 | 43 | 97 |
| Size (MB) | 591 | 386 | 356 | 325 | 485 | 2,143 |

## Checks on every row (0 expected)

|  | 2025-02-03 | 2025-02-04 | 2025-02-05 | 2025-02-06 | 2025-02-07 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
