# Merged stream report: NQM6 + ESM6

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2026-04-20 | 2026-04-21 | 2026-04-22 | 2026-04-23 | 2026-04-24 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQM6 | 18,231,436 | 21,576,730 | 17,068,507 | 24,619,347 | 21,737,744 | 103,233,764 |
| Rows ESM6 | 12,752,859 | 16,644,593 | 11,548,047 | 17,593,625 | 14,564,726 | 73,103,850 |
| Rows written | 30,984,295 | 38,221,323 | 28,616,554 | 42,212,972 | 36,302,470 | 176,337,614 |
| Snapshot rows removed | 11,111 | 11,021 | 9,899 | 11,035 | 10,660 | 53,726 |
| Same ts_recv in both markets | 2 | 1 | 0 | 2 | 1 | 6 |
| Market changes inside an event | 81,190 | 104,016 | 76,675 | 107,891 | 92,880 | 462,652 |
| Rows with no NQ state yet | 3 | 21 | 1 | 17 | 4 | 46 |
| Rows with no ES state yet | 1 | 100 | 16 | 4 | 7 | 128 |
| Size (MB) | 471 | 578 | 440 | 647 | 558 | 2,694 |

## Checks on every row (0 expected)

|  | 2026-04-20 | 2026-04-21 | 2026-04-22 | 2026-04-23 | 2026-04-24 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
