# Phase 5: triple barrier labels

Written by `scripts/build_labels.py`. Do not edit by hand. The conclusions are in `reports/JOURNAL.md`.

Sessions: 2025-02-03, 2025-02-04, 2025-02-05, 2025-02-06, 2025-02-07. Times are in New York.
One decision every 1 second. Barrier = width x expected move. The expected move uses the past only, corrected with the usual shape of the day.
Shape of the day fitted on: 2025-02-03, 2025-02-04.
One single week, and a volatile one: these numbers are not general.

## 1. Is the expected move right?

Horizon of 1 minute, no overlap. Ratio = real move / expected move (root of the mean square). 1 = right. Above 1 = the barriers are too close.
New sessions = not used to fit the shape of the day. This is the honest check.

**NQ**

|  | New sessions, no shape | New sessions, with shape | Training, no shape | Training, with shape |
|---|---:|---:|---:|---:|
| 18:00-03:00 | 1.01 | 1.12 | 1.07 | 1.06 |
| 03:00-08:30 | 0.97 | 0.98 | 1.02 | 1.00 |
| 08:30-09:30 | 1.28 | 1.51 | 1.11 | 1.09 |
| 09:30-10:30 | 1.32 | 1.06 | 1.15 | 0.96 |
| 10:30-16:00 | 1.04 | 1.09 | 0.93 | 0.94 |
| 16:00-17:00 | 1.03 | 1.03 | 1.20 | 1.11 |
| 09:30-09:35 | 2.57 | 1.23 | 1.86 | 0.93 |

## 2. Labels by barrier width

Exit move = size of the move until the exit (barrier or end of the horizon). Cost = real spreads + commission. In ticks, means.
Break-even = share of right directions needed if every decision is traded until its exit. It supposes that being right does not depend on the size of the move.
Narrow = barrier smaller than 2 costs: a won trade gives less than 1 cost.

**NQ, 09:30-10:30**

| Horizon | Width | Up | Down | Neither | Barrier | Exit move | Cost | Narrow | Break-even |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 s | 0.75 | 37.8% | 36.2% | 26.0% | 19.0 | 15.7 | 3.9 | 1.6% | 62.3% |
| 1 min | 0.75 | 40.8% | 36.7% | 22.5% | 46.1 | 39.2 | 4.0 | 0.1% | 55.1% |

**NQ, 10:30-16:00**

| Horizon | Width | Up | Down | Neither | Barrier | Exit move | Cost | Narrow | Break-even |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 s | 0.75 | 36.1% | 36.0% | 27.9% | 11.1 | 8.9 | 3.5 | 13.0% | 69.7% |
| 1 min | 0.75 | 37.7% | 37.5% | 24.8% | 26.8 | 22.2 | 3.6 | 0.5% | 58.1% |

**NQ, All**

| Horizon | Width | Up | Down | Neither | Barrier | Exit move | Cost | Narrow | Break-even |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 s | 0.75 | 32.8% | 32.4% | 34.8% | 8.2 | 6.2 | 4.7 | 67.0% | 88.0% |
| 1 min | 0.75 | 36.7% | 36.2% | 27.1% | 19.6 | 15.6 | 4.7 | 17.9% | 65.1% |

## 3. Stability between the sessions

Up / down / neither, whole session, width 0.75.

**NQ**

| Horizon | 2025-02-03 | 2025-02-04 | 2025-02-05 | 2025-02-06 | 2025-02-07 |
|---|---:|---:|---:|---:|---:|
| 10 s | 33% / 33% / 33% | 33% / 33% / 34% | 33% / 33% / 34% | 33% / 32% / 35% | 31% / 31% / 37% |
| 1 min | 37% / 37% / 26% | 38% / 38% / 24% | 37% / 35% / 28% | 37% / 36% / 27% | 35% / 35% / 30% |

## 4. Number of labels

Two decisions 1 second apart have almost the same label. Without overlap = number of windows that share no time: only this number counts for a statistical test.

|  | Decisions | Without overlap | Dropped, no quote | Dropped, past too short |
|---|---:|---:|---:|---:|
| NQ, 10 s | 410,935 | 41,094 | 60 | 2,960 |
| NQ, 1 min | 410,685 | 6,845 | 55 | 2,965 |
