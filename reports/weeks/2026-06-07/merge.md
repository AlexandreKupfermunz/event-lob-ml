# Merged stream report: NQM6 + ESM6

Written by `scripts/merge_streams.py`. Do not edit by hand.

**All the checks are OK.**

## Content

|  | 2026-06-08 | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Rows NQM6 | 35,852,131 | 45,983,596 | 33,900,365 | 31,935,383 | 20,560,884 | 168,232,359 |
| Rows ESM6 | 19,821,095 | 27,082,944 | 24,161,884 | 23,246,323 | 16,629,936 | 110,942,182 |
| Rows written | 55,673,226 | 73,066,540 | 58,062,249 | 55,181,706 | 37,190,820 | 279,174,541 |
| Snapshot rows removed | 10,774 | 10,390 | 9,213 | 9,598 | 8,631 | 48,606 |
| Same ts_recv in both markets | 2 | 6 | 2 | 2 | 2 | 14 |
| Market changes inside an event | 124,202 | 173,620 | 108,667 | 105,040 | 55,267 | 566,796 |
| Rows with no NQ state yet | 6 | 23 | 6 | 5 | 8 | 48 |
| Rows with no ES state yet | 9 | 18 | 31 | 1 | 3 | 62 |
| Size (MB) | 851 | 1,119 | 895 | 849 | 572 | 4,286 |

## Checks on every row (0 expected)

|  | 2026-06-08 | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Missing or extra rows | 0 | 0 | 0 | 0 | 0 | 0 |
| ts_recv goes back | 0 | 0 | 0 | 0 | 0 | 0 |
| Rows different from the mbo files | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers to the future | 0 | 0 | 0 | 0 | 0 | 0 |
| Pointers too old | 0 | 0 | 0 | 0 | 0 | 0 |
| Distance of new orders different from phase 3 | 0 | 0 | 0 | 0 | 0 | 0 |
