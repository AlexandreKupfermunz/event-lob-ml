# Price of the 13 weeks (plan B)

Written by `scripts/estimate_weeks.py`, prices of Databento on 2026-12-25 11:50 UTC. **Nothing is bought.**

- Each week: Sunday 00:00 UTC to Friday 17:30 New York, `definition` and `mbo`.
- Billable size: 134.8 GB (not compressed).
- Weeks with a broken Sunday snapshot (the book starts on Monday 00:00 UTC): 2026-01-11, 2026-03-01, 2026-04-19, 2026-06-07, 2026-07-26, 2026-09-13, 2026-11-01.
- Rule of the journal: a week with a degraded day is replaced by the next one.

## Weeks

| Week (Sunday) | Role | NQ | Messages | $ | ES | Messages | $ | Week, $ | Of which Sunday, $ | Days with a problem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025-03-23 | training | NQM5 | 84,235,610 | 7.91 | ESM5 | 60,568,601 | 5.69 | 13.59 | 0.05 | none |
| 2025-05-11 | training | NQM5 | 66,995,376 | 6.29 | ESM5 | 55,598,894 | 5.22 | 11.51 | 0.09 | none |
| 2025-07-06 | training | NQU5 | 56,032,611 | 5.26 | ESU5 | 39,175,713 | 3.68 | 8.94 | 0.05 | none |
| 2025-08-17 | training | NQU5 | 65,694,004 | 6.17 | ESU5 | 54,506,424 | 5.12 | 11.28 | 0.02 | none |
| 2025-10-05 | training | NQZ5 | 81,409,233 | 7.64 | ESZ5 | 58,341,318 | 5.48 | 13.12 | 0.04 | none |
| 2025-11-30 | training | NQZ5 | 99,384,431 | 9.33 | ESZ5 | 63,668,328 | 5.98 | 15.31 | 0.04 | none |
| 2026-01-11 | training | NQH6 | 90,224,268 | 8.47 | ESH6 | 60,225,050 | 5.65 | 14.12 | 0.03 | none |
| 2026-03-01 | training | NQH6 | 137,894,888 | 12.95 | ESH6 | 110,248,899 | 10.35 | 23.30 | 0.10 | none |
| 2026-04-19 | validation | NQM6 | 104,039,068 | 9.77 | ESM6 | 73,529,142 | 6.90 | 16.67 | 0.11 | none |
| 2026-06-07 | validation | NQM6 | 170,052,038 | 15.96 | ESM6 | 111,689,116 | 10.49 | 26.45 | 0.24 | none |
| 2026-07-26 | final test | NQU6 | 159,289,565 | 14.95 | ESU6 | 85,268,329 | 8.00 | 22.96 | 0.09 | none |
| 2026-09-13 | final test | NQZ6 | 92,136,516 | 8.65 | ESZ6 | 53,008,099 | 4.98 | 13.63 | 0.10 | none |
| 2026-11-01 | final test | NQZ6 | 244,344,387 | 22.94 | ESZ6 | 129,869,605 | 12.19 | 35.13 | 0.08 | 2026-11-01 degraded |
| **Total** |  |  | 1,451,731,995 | 136.28 |  | 955,697,518 | 89.72 | 226.00 | 1.05 |  |

## Budget

Credits left: $111.74. Personal budget: $100 at most. Taxes are not included.

| Choice | Weeks | Price, $ | To pay after the credits, $ | Inside the personal budget |
|---|---:|---:|---:|---:|
| All the weeks | 13 | 226.00 | 114.26 | **no** |
| Then without 2025-05-11 | 12 | 214.49 | 102.75 | **no** |
| Then without 2025-10-05 | 11 | 201.37 | 89.63 | yes |
| Then without 2026-01-11 | 10 | 187.25 | 75.51 | yes |
