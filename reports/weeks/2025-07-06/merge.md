# Merged stream report: NQU5 + ESU5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-07-07 | 2025-07-08 | 2025-07-09 | 2025-07-10 | 2025-07-11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQU5 | 12,540,205 | 11,278,836 | 10,702,141 | 9,559,483 | 11,937,535 | 56,018,200 |
| Rows ESU5 | 8,810,576 | 7,843,678 | 7,694,303 | 6,349,060 | 8,431,728 | 39,129,345 |
| Rows written | 21,350,781 | 19,122,514 | 18,396,444 | 15,908,543 | 20,369,263 | 95,147,545 |
| Snapshot rows removed | 13,640 | 11,223 | 11,403 | 12,528 | 11,985 | 60,779 |
| Same ts_recv in both markets | 2 | 0 | 1 | 0 | 1 | 4 |
| Market changes inside an event | 62,872 | 55,675 | 54,125 | 43,130 | 56,098 | 271,900 |
| Rows with no NQ state yet | 25 | 48 | 184 | 79 | 221 | 557 |
| Rows with no ES state yet | 6 | 75 | 28 | 40 | 14 | 163 |
| Size (MB) | 317 | 279 | 270 | 238 | 306 | 1,410 |

## Checks on every row (0 expected)

|  | 2025-07-07 | 2025-07-08 | 2025-07-09 | 2025-07-10 | 2025-07-11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
