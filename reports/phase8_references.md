# Phase 8: simple references for the next message

Written by `scripts/measure_references.py`. Do not edit by hand.

- Loss in bits per message: lower is better. One bit less = twice more probability on what happened.
- Counted on 2025-02-03, 2025-02-04. The validation day is 2025-02-05. The test day of round 1 is not used.
- `frequencies`: how often each value comes. `previous message`: reads only the message before.
- `chained`: the fields are predicted one after the other, so the action helps to predict the rest.
- The market is supposed to be known for the other fields. In NQ+ES, its own loss is apart.
- `first of event`: only the first message of each event. The end of an event is easy to guess.
- The losses of two streams are not comparable: the time field is not the same.
- A good loss on the next message does not show that the price can be predicted.

## Total loss, market excluded

| Stream, market | Reference | 2025-02-03 | 2025-02-03, first of event | 2025-02-04 | 2025-02-04, first of event | 2025-02-05 | 2025-02-05, first of event |
|---|---:|---:|---:|---:|---:|---:|---:|
| NQ, NQ | frequencies | 10.75 | 10.54 | 11.30 | 11.16 | 11.34 | 11.20 |
| NQ, NQ | frequencies, chained | 9.17 | 9.26 | 9.46 | 9.58 | 9.36 | 9.50 |
| NQ, NQ | previous message | 9.29 | 9.78 | 9.74 | 10.27 | 9.70 | 10.29 |
| NQ, NQ | previous message, chained | 8.04 | 8.55 | 8.25 | 8.77 | 8.09 | 8.65 |
| ES, ES | frequencies | 10.84 | 11.60 | 10.65 | 11.20 | 10.42 | 10.87 |
| ES, ES | frequencies, chained | 9.44 | 10.28 | 9.38 | 10.03 | 9.29 | 9.87 |
| ES, ES | previous message | 8.69 | 10.30 | 8.72 | 9.98 | 8.58 | 9.70 |
| ES, ES | previous message, chained | 7.53 | 9.01 | 7.60 | 8.77 | 7.56 | 8.63 |
| NQ+ES, NQ | frequencies | 10.74 | 10.53 | 11.30 | 11.17 | 11.36 | 11.22 |
| NQ+ES, ES | frequencies | 10.76 | 11.50 | 10.57 | 11.10 | 10.32 | 10.76 |
| NQ+ES, NQ | frequencies, chained | 9.16 | 9.25 | 9.47 | 9.60 | 9.39 | 9.53 |
| NQ+ES, ES | frequencies, chained | 9.38 | 10.21 | 9.30 | 9.94 | 9.19 | 9.76 |
| NQ+ES, NQ | previous message | 9.31 | 9.76 | 9.80 | 10.29 | 9.77 | 10.32 |
| NQ+ES, ES | previous message | 8.64 | 10.22 | 8.62 | 9.85 | 8.46 | 9.55 |
| NQ+ES, NQ | previous message, chained | 8.06 | 8.54 | 8.29 | 8.79 | 8.14 | 8.69 |
| NQ+ES, ES | previous message, chained | 7.55 | 9.02 | 7.59 | 8.75 | 7.52 | 8.57 |

## NQ, NQ messages, 2025-02-05

Every message.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| action | 1.88 | 1.88 | 1.54 | 1.54 |
| side | 1.07 | 0.99 | 0.92 | 0.82 |
| distance | 3.09 | 2.59 | 2.71 | 2.25 |
| new_distance | 1.30 | 0.40 | 1.22 | 0.37 |
| size | 0.44 | 0.25 | 0.30 | 0.20 |
| market_gap_ns | 3.55 | 3.25 | 3.02 | 2.92 |
| Sum, market excluded | 11.34 | 9.36 | 9.70 | 8.09 |

First message of each event.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| action | 1.72 | 1.72 | 1.61 | 1.61 |
| side | 1.01 | 1.00 | 0.97 | 0.89 |
| distance | 3.15 | 2.71 | 2.91 | 2.44 |
| new_distance | 1.39 | 0.43 | 1.32 | 0.41 |
| size | 0.36 | 0.24 | 0.28 | 0.19 |
| market_gap_ns | 3.57 | 3.41 | 3.20 | 3.12 |
| Sum, market excluded | 11.20 | 9.50 | 10.29 | 8.65 |

Sum by part of the day, market excluded.

| Part of the day | Messages | frequencies | frequencies, first of event | frequencies, chained | frequencies, chained, first of event | previous message | previous message, first of event | previous message, chained | previous message, chained, first of event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18:00-03:00 | 1,364,358 | 12.54 | 12.55 | 10.14 | 10.29 | 10.89 | 11.44 | 8.85 | 9.35 |
| 03:00-08:30 | 1,500,434 | 12.17 | 12.15 | 9.91 | 10.07 | 10.53 | 11.14 | 8.64 | 9.20 |
| 08:30-09:30 | 352,765 | 11.92 | 11.88 | 9.81 | 10.01 | 10.21 | 11.01 | 8.51 | 9.27 |
| 09:30-10:30 | 3,249,518 | 11.07 | 10.85 | 9.12 | 9.23 | 9.50 | 10.06 | 7.93 | 8.47 |
| 10:30-16:00 | 6,222,262 | 10.96 | 10.80 | 9.12 | 9.25 | 9.33 | 9.89 | 7.83 | 8.38 |
| 16:00-17:00 | 278,482 | 11.65 | 11.54 | 10.23 | 10.53 | 9.63 | 10.68 | 8.56 | 9.70 |

## ES, ES messages, 2025-02-05

Every message.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| action | 1.84 | 1.84 | 1.37 | 1.37 |
| side | 1.00 | 1.00 | 0.81 | 0.65 |
| distance | 1.92 | 1.76 | 1.60 | 1.43 |
| new_distance | 0.76 | 0.23 | 0.69 | 0.21 |
| size | 1.41 | 1.32 | 1.36 | 1.27 |
| market_gap_ns | 3.49 | 3.13 | 2.75 | 2.63 |
| Sum, market excluded | 10.42 | 9.29 | 8.58 | 7.56 |

First message of each event.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| action | 1.71 | 1.71 | 1.49 | 1.49 |
| side | 1.00 | 1.00 | 0.94 | 0.77 |
| distance | 2.14 | 1.98 | 1.90 | 1.71 |
| new_distance | 0.82 | 0.27 | 0.77 | 0.25 |
| size | 1.47 | 1.38 | 1.43 | 1.34 |
| market_gap_ns | 3.73 | 3.52 | 3.16 | 3.07 |
| Sum, market excluded | 10.87 | 9.87 | 9.70 | 8.63 |

Sum by part of the day, market excluded.

| Part of the day | Messages | frequencies | frequencies, first of event | frequencies, chained | frequencies, chained, first of event | previous message | previous message, first of event | previous message, chained | previous message, chained, first of event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18:00-03:00 | 728,189 | 12.53 | 13.24 | 10.51 | 11.19 | 10.49 | 11.71 | 8.80 | 9.88 |
| 03:00-08:30 | 1,008,218 | 11.51 | 12.04 | 9.86 | 10.41 | 9.70 | 10.75 | 8.24 | 9.19 |
| 08:30-09:30 | 311,835 | 10.50 | 11.06 | 9.32 | 10.04 | 8.42 | 9.84 | 7.44 | 8.81 |
| 09:30-10:30 | 2,455,654 | 9.93 | 10.32 | 8.82 | 9.34 | 8.19 | 9.26 | 7.19 | 8.20 |
| 10:30-16:00 | 5,549,149 | 10.14 | 10.54 | 9.20 | 9.78 | 8.31 | 9.40 | 7.45 | 8.51 |
| 16:00-17:00 | 212,068 | 10.83 | 11.48 | 9.87 | 10.82 | 8.50 | 10.19 | 7.73 | 9.47 |

## NQ+ES, NQ messages, 2025-02-05

Every message.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| market | 0.85 | 0.85 | 0.63 | 0.63 |
| action | 1.88 | 1.88 | 1.55 | 1.55 |
| side | 1.07 | 0.99 | 0.94 | 0.82 |
| distance | 3.09 | 2.59 | 2.73 | 2.26 |
| new_distance | 1.30 | 0.40 | 1.22 | 0.38 |
| size | 0.44 | 0.25 | 0.30 | 0.20 |
| gap_ns | 3.57 | 3.28 | 3.04 | 2.94 |
| Sum, market excluded | 11.36 | 9.39 | 9.77 | 8.14 |

First message of each event.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| market | 0.85 | 0.85 | 0.68 | 0.68 |
| action | 1.72 | 1.72 | 1.61 | 1.61 |
| side | 1.01 | 1.00 | 0.98 | 0.88 |
| distance | 3.15 | 2.71 | 2.92 | 2.45 |
| new_distance | 1.39 | 0.43 | 1.32 | 0.41 |
| size | 0.36 | 0.24 | 0.28 | 0.19 |
| gap_ns | 3.59 | 3.44 | 3.21 | 3.14 |
| Sum, market excluded | 11.22 | 9.53 | 10.32 | 8.69 |

Sum by part of the day, market excluded.

| Part of the day | Messages | frequencies | frequencies, first of event | frequencies, chained | frequencies, chained, first of event | previous message | previous message, first of event | previous message, chained | previous message, chained, first of event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18:00-03:00 | 1,364,358 | 12.54 | 12.55 | 10.14 | 10.29 | 10.87 | 11.39 | 8.85 | 9.34 |
| 03:00-08:30 | 1,500,434 | 12.16 | 12.14 | 9.91 | 10.07 | 10.53 | 11.11 | 8.65 | 9.20 |
| 08:30-09:30 | 352,765 | 11.91 | 11.87 | 9.81 | 10.02 | 10.23 | 11.00 | 8.52 | 9.26 |
| 09:30-10:30 | 3,249,518 | 11.10 | 10.88 | 9.15 | 9.27 | 9.58 | 10.10 | 7.99 | 8.52 |
| 10:30-16:00 | 6,222,262 | 10.99 | 10.83 | 9.17 | 9.30 | 9.43 | 9.95 | 7.90 | 8.43 |
| 16:00-17:00 | 278,482 | 11.65 | 11.54 | 10.24 | 10.55 | 9.66 | 10.68 | 8.59 | 9.70 |

## NQ+ES, ES messages, 2025-02-05

Every message.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| market | 1.16 | 1.16 | 0.95 | 0.95 |
| action | 1.84 | 1.84 | 1.39 | 1.39 |
| side | 1.00 | 1.00 | 0.83 | 0.66 |
| distance | 1.92 | 1.76 | 1.60 | 1.46 |
| new_distance | 0.76 | 0.23 | 0.69 | 0.22 |
| size | 1.41 | 1.32 | 1.36 | 1.27 |
| gap_ns | 3.39 | 3.03 | 2.60 | 2.52 |
| Sum, market excluded | 10.32 | 9.19 | 8.46 | 7.52 |

First message of each event.

| Field | frequencies | frequencies, chained | previous message | previous message, chained |
|---|---:|---:|---:|---:|
| market | 1.16 | 1.16 | 1.14 | 1.14 |
| action | 1.71 | 1.71 | 1.51 | 1.51 |
| side | 1.00 | 1.00 | 0.97 | 0.77 |
| distance | 2.14 | 1.98 | 1.89 | 1.74 |
| new_distance | 0.82 | 0.27 | 0.77 | 0.26 |
| size | 1.47 | 1.38 | 1.43 | 1.34 |
| gap_ns | 3.61 | 3.41 | 2.99 | 2.95 |
| Sum, market excluded | 10.76 | 9.76 | 9.55 | 8.57 |

Sum by part of the day, market excluded.

| Part of the day | Messages | frequencies | frequencies, first of event | frequencies, chained | frequencies, chained, first of event | previous message | previous message, first of event | previous message, chained | previous message, chained, first of event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18:00-03:00 | 728,189 | 12.29 | 12.98 | 10.28 | 10.92 | 10.30 | 11.49 | 8.66 | 9.69 |
| 03:00-08:30 | 1,008,218 | 11.37 | 11.88 | 9.72 | 10.25 | 9.57 | 10.60 | 8.17 | 9.09 |
| 08:30-09:30 | 311,835 | 10.41 | 10.95 | 9.23 | 9.93 | 8.32 | 9.71 | 7.39 | 8.73 |
| 09:30-10:30 | 2,455,654 | 9.83 | 10.20 | 8.72 | 9.23 | 8.07 | 9.10 | 7.13 | 8.12 |
| 10:30-16:00 | 5,549,149 | 10.07 | 10.45 | 9.13 | 9.70 | 8.21 | 9.27 | 7.42 | 8.47 |
| 16:00-17:00 | 212,068 | 10.72 | 11.32 | 9.75 | 10.66 | 8.42 | 10.07 | 7.68 | 9.38 |
