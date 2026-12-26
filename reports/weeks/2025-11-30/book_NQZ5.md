# Phase 3 book report: NQZ5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-12-01: OK
- 2025-12-02: OK
- 2025-12-03: OK
- 2025-12-04: OK
- 2025-12-05: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-11-30 19:00:00 | 2,588 | 1,514 | 0 | 0 |
| 2025-12-01 19:00:00 | 2,536 | 1,489 | 0 | 0 |
| 2025-12-02 19:00:00 | 2,530 | 1,471 | 0 | 0 |
| 2025-12-03 19:00:00 | 2,572 | 1,518 | 0 | 0 |
| 2025-12-04 19:00:00 | 2,537 | 1,498 | 0 | 0 |

## Messages, trades and queues

|  | 2025-12-01 | 2025-12-02 | 2025-12-03 | 2025-12-04 | 2025-12-05 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 20,838,792 | 21,718,297 | 16,413,870 | 18,238,582 | 16,326,710 | 93,536,251 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 388,528 | 372,413 | 321,954 | 334,821 | 326,658 | 1,744,374 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 7 | 4 | 0 | 2 | 3 | 16 |
| Filled resting orders | 528,944 | 512,735 | 447,787 | 468,559 | 453,309 | 2,411,334 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 984 | 1,263 | 878 | 1,194 | 812 | 5,131 |
| FIFO tests (orders ahead of the last fill) | 153,707 | 152,293 | 136,554 | 146,331 | 137,885 | 726,770 |
| skipped, cancelled by CME (self-match prevention) | 3,765 | 2,871 | 2,672 | 4,283 | 3,244 | 16,835 |
| Events that reload 2 icebergs or more at one price | 30 | 42 | 16 | 34 | 34 | 156 |
| FIFO errors after such an event (known limit) | 0 | 2 | 0 | 0 | 0 | 2 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-11-30 17:45:01 | 39.2 | 19 | 0 | before the open |
| 2025-11-30 17:52:37 | 443.0 | 243 | 0 | before the open |
| 2025-12-01 17:45:00 | 899.8 | 313 | 0 | before the open |
| 2025-12-02 17:45:01 | 898.5 | 346 | 0 | before the open |
| 2025-12-03 17:53:39 | 380.7 | 132 | 0 | before the open |
| 2025-12-04 17:56:51 | 188.8 | 63 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-12-01 | 2,339 | 0.812 | 0.0013 |
| 2025-12-02 | 2,339 | 0.805 | 0.0016 |
| 2025-12-03 | 2,339 | 0.614 | 0.0024 |
| 2025-12-04 | 2,339 | 0.767 | 0.0000 |
| 2025-12-05 | 2,339 | 0.810 | 0.0001 |
