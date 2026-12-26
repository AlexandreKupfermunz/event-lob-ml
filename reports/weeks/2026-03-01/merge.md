# Merged stream report: NQH6 + ESH6

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2026-03-02 | 2026-03-03 | 2026-03-04 | 2026-03-05 | 2026-03-06 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQH6 | 23,089,004 | 30,590,982 | 25,004,209 | 29,453,215 | 29,038,884 | 137,176,294 |
| Rows ESH6 | 19,098,160 | 25,836,286 | 17,373,369 | 22,973,838 | 24,541,893 | 109,823,546 |
| Rows written | 42,187,164 | 56,427,268 | 42,377,578 | 52,427,053 | 53,580,777 | 246,999,840 |
| Snapshot rows removed | 11,252 | 11,790 | 11,029 | 9,029 | 11,253 | 54,353 |
| Same ts_recv in both markets | 4 | 3 | 1 | 1 | 5 | 14 |
| Market changes inside an event | 93,391 | 96,918 | 81,284 | 111,274 | 117,507 | 500,374 |
| Rows with no NQ state yet | 169 | 12 | 1 | 55 | 5 | 242 |
| Rows with no ES state yet | 64 | 9 | 64 | 82 | 19 | 238 |
| Size (MB) | 638 | 837 | 644 | 794 | 813 | 3,726 |

## Checks on every row (0 expected)

|  | 2026-03-02 | 2026-03-03 | 2026-03-04 | 2026-03-05 | 2026-03-06 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
