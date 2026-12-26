# Phase 3 book report: ESH6

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2026-03-02: OK
- 2026-03-03: OK
- 2026-03-04: OK
- 2026-03-05: OK
- 2026-03-06: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2026-03-02 19:00:00 | 9,114 | 1,385 | 0 | 0 |
| 2026-03-03 19:00:00 | 8,986 | 1,474 | 0 | 0 |
| 2026-03-04 19:00:00 | 6,925 | 1,320 | 0 | 0 |
| 2026-03-05 19:00:00 | 8,964 | 1,418 | 0 | 0 |

## Messages, trades and queues

|  | 2026-03-02 | 2026-03-03 | 2026-03-04 | 2026-03-05 | 2026-03-06 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 16,364,704 | 22,220,651 | 15,016,736 | 19,974,825 | 21,579,209 | 95,156,125 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 623,840 | 850,731 | 555,000 | 681,842 | 715,079 | 3,426,492 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 1 | 4 | 0 | 0 | 2 | 7 |
| Filled resting orders | 1,326,851 | 1,760,140 | 1,143,058 | 1,459,452 | 1,437,870 | 7,127,371 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,843 | 4,707 | 2,931 | 4,050 | 3,440 | 17,971 |
| FIFO tests (orders ahead of the last fill) | 732,814 | 944,190 | 611,830 | 806,896 | 753,091 | 3,848,821 |
| skipped, cancelled by CME (self-match prevention) | 16,330 | 18,965 | 11,578 | 13,713 | 15,598 | 76,184 |
| Events that reload 2 icebergs or more at one price | 111 | 123 | 123 | 125 | 92 | 574 |
| FIFO errors after such an event (known limit) | 41 | 32 | 36 | 8 | 28 | 145 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-03-02 17:45:00 | 899.8 | 1,304 | 0 | before the open |
| 2026-03-03 17:54:13 | 346.5 | 1,075 | 0 | before the open |
| 2026-03-04 17:45:00 | 899.3 | 713 | 0 | before the open |
| 2026-03-05 17:45:00 | 899.6 | 930 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-03-02 | 2,339 | 0.844 | 0.0006 |
| 2026-03-03 | 2,339 | 0.805 | 0.0061 |
| 2026-03-04 | 2,339 | 0.735 | 0.0025 |
| 2026-03-05 | 2,339 | 0.866 | 0.0047 |
| 2026-03-06 | 2,339 | 0.840 | 0.0000 |
