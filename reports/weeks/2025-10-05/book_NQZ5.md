# Phase 3 book report: NQZ5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-10-06: OK
- 2025-10-07: OK
- 2025-10-08: OK
- 2025-10-09: OK
- 2025-10-10: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-10-05 20:00:00 | 2,821 | 1,536 | 0 | 0 |
| 2025-10-06 20:00:00 | 2,842 | 1,583 | 0 | 0 |
| 2025-10-07 20:00:00 | 2,906 | 1,599 | 0 | 0 |
| 2025-10-08 20:00:00 | 3,042 | 1,642 | 0 | 0 |
| 2025-10-09 20:00:00 | 2,783 | 1,556 | 0 | 0 |

## Messages, trades and queues

|  | 2025-10-06 | 2025-10-07 | 2025-10-08 | 2025-10-09 | 2025-10-10 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 12,042,809 | 13,823,617 | 9,849,605 | 13,988,117 | 25,586,342 | 75,290,490 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 262,971 | 331,011 | 271,232 | 310,030 | 643,241 | 1,818,485 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 3 | 4 | 1 | 4 | 3 | 15 |
| Filled resting orders | 376,854 | 480,342 | 397,487 | 454,014 | 842,048 | 2,550,745 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,007 | 1,317 | 1,006 | 893 | 2,652 | 6,875 |
| FIFO tests (orders ahead of the last fill) | 122,377 | 160,327 | 135,787 | 156,908 | 213,759 | 789,158 |
| skipped, cancelled by CME (self-match prevention) | 1,803 | 2,319 | 2,210 | 4,279 | 6,918 | 17,529 |
| Events that reload 2 icebergs or more at one price | 32 | 22 | 23 | 20 | 45 | 142 |
| FIFO errors after such an event (known limit) | 7 | 0 | 2 | 1 | 2 | 12 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-10-05 17:05:32 | 132.1 | 1 | 0 | before the open |
| 2025-10-05 17:15:00 | 2699.7 | 534 | 0 | before the open |
| 2025-10-06 17:48:18 | 701.1 | 349 | 0 | before the open |
| 2025-10-07 17:45:28 | 871.6 | 389 | 0 | before the open |
| 2025-10-08 17:45:17 | 882.0 | 352 | 0 | before the open |
| 2025-10-09 17:48:17 | 702.9 | 380 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-10-06 | 2,339 | 0.746 | 0.0001 |
| 2025-10-07 | 2,339 | 0.814 | 0.0017 |
| 2025-10-08 | 2,339 | 0.797 | 0.0010 |
| 2025-10-09 | 2,339 | 0.821 | 0.0008 |
| 2025-10-10 | 2,339 | 0.641 | 0.0003 |
