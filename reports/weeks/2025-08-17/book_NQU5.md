# Phase 3 book report: NQU5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-08-18: OK
- 2025-08-19: OK
- 2025-08-20: OK
- 2025-08-21: OK
- 2025-08-22: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-08-17 20:00:00 | 2,732 | 1,578 | 0 | 0 |
| 2025-08-18 20:00:00 | 2,737 | 1,608 | 0 | 0 |
| 2025-08-19 20:00:00 | 3,132 | 1,796 | 0 | 0 |
| 2025-08-20 20:00:00 | 2,911 | 1,770 | 0 | 0 |
| 2025-08-21 20:00:00 | 2,734 | 1,766 | 0 | 0 |

## Messages, trades and queues

|  | 2025-08-18 | 2025-08-19 | 2025-08-20 | 2025-08-21 | 2025-08-22 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 8,372,760 | 11,270,399 | 15,245,558 | 13,183,673 | 11,764,595 | 59,836,985 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 254,183 | 353,185 | 462,070 | 354,175 | 328,477 | 1,752,090 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 3 | 7 | 3 | 4 | 5 | 22 |
| Filled resting orders | 364,637 | 503,545 | 643,196 | 484,479 | 436,060 | 2,431,917 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 686 | 1,139 | 1,706 | 1,147 | 925 | 5,603 |
| FIFO tests (orders ahead of the last fill) | 120,508 | 163,562 | 195,136 | 142,003 | 116,222 | 737,431 |
| skipped, cancelled by CME (self-match prevention) | 1,836 | 2,656 | 3,628 | 2,556 | 1,943 | 12,619 |
| Events that reload 2 icebergs or more at one price | 14 | 17 | 49 | 7 | 6 | 93 |
| FIFO errors after such an event (known limit) | 0 | 0 | 2 | 0 | 0 | 2 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-08-17 17:29:12 | 1.5 | 1 | 0 | before the open |
| 2025-08-17 17:42:58 | 1.2 | 1 | 0 | before the open |
| 2025-08-17 17:43:01 | 1.1 | 1 | 0 | before the open |
| 2025-08-17 17:45:44 | 555.4 | 34 | 0 | before the open |
| 2025-08-17 17:55:00 | 299.7 | 129 | 0 | before the open |
| 2025-08-18 17:51:45 | 62.5 | 2 | 0 | before the open |
| 2025-08-18 17:58:27 | 92.8 | 106 | 0 | before the open |
| 2025-08-19 17:50:40 | 559.9 | 323 | 0 | before the open |
| 2025-08-20 17:46:45 | 794.6 | 224 | 0 | before the open |
| 2025-08-21 17:46:48 | 791.1 | 346 | 0 | before the open |
| 2025-08-22 10:08:39 | 5.0 | 1,828 | 0 | pause, ended by an auction |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-08-18 | 2,339 | 0.834 | 0.0018 |
| 2025-08-19 | 2,339 | 0.814 | 0.0000 |
| 2025-08-20 | 2,339 | 0.754 | 0.0010 |
| 2025-08-21 | 2,339 | 0.756 | 0.0000 |
| 2025-08-22 | 2,339 | 0.577 | 0.0006 |
