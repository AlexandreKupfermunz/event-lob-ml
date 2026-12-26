# Merged stream report: NQU5 + ESU5

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2025-08-18 | 2025-08-19 | 2025-08-20 | 2025-08-21 | 2025-08-22 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQU5 | 9,224,622 | 12,455,580 | 16,797,058 | 14,370,677 | 12,830,957 | 65,678,894 |
| Rows ESU5 | 7,634,163 | 9,503,645 | 12,906,791 | 11,866,805 | 12,546,854 | 54,458,258 |
| Rows written | 16,858,785 | 21,959,225 | 29,703,849 | 26,237,482 | 25,377,811 | 120,137,152 |
| Snapshot rows removed | 17,048 | 11,483 | 11,641 | 11,395 | 11,709 | 63,276 |
| Same ts_recv in both markets | 0 | 3 | 4 | 2 | 3 | 12 |
| Market changes inside an event | 50,883 | 67,774 | 95,632 | 78,961 | 73,521 | 366,771 |
| Rows with no NQ state yet | 110 | 29 | 13 | 5 | 10 | 167 |
| Rows with no ES state yet | 5 | 27 | 1 | 7 | 1 | 41 |
| Size (MB) | 253 | 331 | 440 | 400 | 381 | 1,805 |

## Checks on every row (0 expected)

|  | 2025-08-18 | 2025-08-19 | 2025-08-20 | 2025-08-21 | 2025-08-22 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
