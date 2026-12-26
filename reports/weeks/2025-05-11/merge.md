# Merged stream report: NQM5 + ESM5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-05-12 | 2025-05-13 | 2025-05-14 | 2025-05-15 | 2025-05-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQM5 | 15,870,438 | 12,428,617 | 13,855,237 | 14,294,985 | 10,532,946 | 66,982,223 |
| Rows ESM5 | 13,808,898 | 10,623,495 | 10,347,200 | 11,649,893 | 9,128,769 | 55,558,255 |
| Rows written | 29,679,336 | 23,052,112 | 24,202,437 | 25,944,878 | 19,661,715 | 122,540,478 |
| Snapshot rows removed | 13,730 | 9,923 | 10,319 | 9,803 | 10,017 | 53,792 |
| Same ts_recv in both markets | 1 | 1 | 1 | 1 | 3 | 7 |
| Market changes inside an event | 86,418 | 67,445 | 65,751 | 75,581 | 56,267 | 351,462 |
| Rows with no NQ state yet | 9 | 11 | 8 | 85 | 6 | 119 |
| Rows with no ES state yet | 15 | 1 | 27 | 36 | 9 | 88 |
| Size (MB) | 442 | 349 | 361 | 395 | 298 | 1,845 |

## Checks on every row (0 expected)

|  | 2025-05-12 | 2025-05-13 | 2025-05-14 | 2025-05-15 | 2025-05-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
