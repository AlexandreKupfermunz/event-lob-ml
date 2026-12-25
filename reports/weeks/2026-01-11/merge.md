# Merged stream report: NQH6 + ESH6

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2026-01-12 | 2026-01-13 | 2026-01-14 | 2026-01-15 | 2026-01-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQH6 | 13,932,997 | 19,234,697 | 21,608,441 | 19,159,880 | 16,077,311 | 90,013,326 |
| Rows ESH6 | 8,093,009 | 12,065,972 | 16,844,485 | 12,498,366 | 10,567,348 | 60,069,180 |
| Rows written | 22,026,006 | 31,300,669 | 38,452,926 | 31,658,246 | 26,644,659 | 150,082,506 |
| Snapshot rows removed | 11,998 | 12,751 | 11,623 | 11,018 | 11,680 | 59,070 |
| Same ts_recv in both markets | 1 | 2 | 7 | 1 | 3 | 14 |
| Market changes inside an event | 51,546 | 75,922 | 101,050 | 75,774 | 65,766 | 370,058 |
| Rows with no NQ state yet | 107 | 26 | 24 | 14 | 28 | 199 |
| Rows with no ES state yet | 62 | 1 | 1 | 1 | 25 | 90 |
| Size (MB) | 326 | 465 | 575 | 474 | 394 | 2,234 |

## Checks on every row (0 expected)

|  | 2026-01-12 | 2026-01-13 | 2026-01-14 | 2026-01-15 | 2026-01-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
