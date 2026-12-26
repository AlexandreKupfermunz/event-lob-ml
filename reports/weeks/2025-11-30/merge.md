# Merged stream report: NQZ5 + ESZ5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-12-01 | 2025-12-02 | 2025-12-03 | 2025-12-04 | 2025-12-05 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQZ5 | 22,129,757 | 22,971,427 | 17,491,255 | 19,366,238 | 17,412,095 | 99,370,772 |
| Rows ESZ5 | 14,409,919 | 13,780,330 | 11,958,021 | 12,235,406 | 11,230,805 | 63,614,481 |
| Rows written | 36,539,676 | 36,751,757 | 29,449,276 | 31,601,644 | 28,642,900 | 162,985,253 |
| Snapshot rows removed | 18,173 | 12,240 | 11,986 | 12,458 | 12,649 | 67,506 |
| Same ts_recv in both markets | 5 | 4 | 3 | 3 | 4 | 19 |
| Market changes inside an event | 88,591 | 91,074 | 70,615 | 76,810 | 72,775 | 399,865 |
| Rows with no NQ state yet | 3 | 14 | 13 | 23 | 6 | 59 |
| Rows with no ES state yet | 5 | 1 | 2 | 137 | 9 | 154 |
| Size (MB) | 539 | 551 | 441 | 471 | 426 | 2,428 |

## Checks on every row (0 expected)

|  | 2025-12-01 | 2025-12-02 | 2025-12-03 | 2025-12-04 | 2025-12-05 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
