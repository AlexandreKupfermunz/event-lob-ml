# Phase 3 book report: ESZ5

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
| 2025-10-05 20:00:00 | 9,016 | 1,267 | 0 | 0 |
| 2025-10-06 20:00:00 | 10,261 | 1,262 | 0 | 0 |
| 2025-10-07 20:00:00 | 9,960 | 1,225 | 0 | 1 |
| 2025-10-08 20:00:00 | 10,314 | 1,270 | 0 | 0 |
| 2025-10-09 20:00:00 | 9,966 | 1,257 | 0 | 0 |

## Messages, trades and queues

|  | 2025-10-06 | 2025-10-07 | 2025-10-08 | 2025-10-09 | 2025-10-10 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 8,052,377 | 9,370,096 | 5,754,211 | 8,331,911 | 15,948,062 | 47,456,657 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 313,610 | 411,767 | 288,696 | 380,961 | 889,039 | 2,284,073 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 0 | 0 | 0 |
| Filled resting orders | 739,589 | 1,005,643 | 694,602 | 936,776 | 1,860,831 | 5,237,441 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,517 | 4,095 | 2,612 | 3,645 | 11,228 | 24,097 |
| FIFO tests (orders ahead of the last fill) | 451,390 | 626,005 | 429,731 | 589,058 | 1,013,000 | 3,109,184 |
| skipped, cancelled by CME (self-match prevention) | 17,291 | 21,124 | 16,157 | 22,196 | 24,867 | 101,635 |
| Events that reload 2 icebergs or more at one price | 59 | 164 | 108 | 101 | 538 | 970 |
| FIFO errors after such an event (known limit) | 27 | 55 | 52 | 36 | 76 | 246 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-10-05 17:15:00 | 2699.8 | 1,661 | 0 | before the open |
| 2025-10-06 17:53:03 | 1.5 | 2 | 0 | before the open |
| 2025-10-06 17:55:08 | 291.6 | 581 | 0 | before the open |
| 2025-10-07 17:45:41 | 858.6 | 724 | 0 | before the open |
| 2025-10-08 17:45:01 | 899.0 | 941 | 0 | before the open |
| 2025-10-09 17:51:03 | 536.3 | 726 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-10-06 | 2,339 | 0.825 | 0.0000 |
| 2025-10-07 | 2,339 | 0.858 | 0.0002 |
| 2025-10-08 | 2,339 | 0.840 | 0.0000 |
| 2025-10-09 | 2,339 | 0.736 | 0.0003 |
| 2025-10-10 | 2,339 | 0.598 | 0.0002 |
