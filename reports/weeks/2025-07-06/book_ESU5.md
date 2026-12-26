# Phase 3 book report: ESU5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-07-07: OK
- 2025-07-08: OK
- 2025-07-09: OK
- 2025-07-10: OK
- 2025-07-11: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-07-06 20:00:00 | 7,111 | 1,440 | 0 | 0 |
| 2025-07-07 20:00:00 | 8,594 | 1,392 | 0 | 1 |
| 2025-07-08 20:00:00 | 8,686 | 1,390 | 0 | 0 |
| 2025-07-09 20:00:00 | 9,684 | 1,425 | 0 | 0 |
| 2025-07-10 20:00:00 | 9,368 | 1,456 | 0 | 0 |

## Messages, trades and queues

|  | 2025-07-07 | 2025-07-08 | 2025-07-09 | 2025-07-10 | 2025-07-11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 6,966,725 | 6,246,290 | 6,064,682 | 5,040,860 | 6,804,578 | 31,123,135 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 388,934 | 328,899 | 317,617 | 265,832 | 333,405 | 1,634,687 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 0 | 0 | 0 |
| Filled resting orders | 892,642 | 771,922 | 787,586 | 629,621 | 783,207 | 3,864,978 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,080 | 1,428 | 2,002 | 1,229 | 1,647 | 8,386 |
| FIFO tests (orders ahead of the last fill) | 529,488 | 467,791 | 496,494 | 386,071 | 474,335 | 2,354,179 |
| skipped, cancelled by CME (self-match prevention) | 14,168 | 14,585 | 16,410 | 14,008 | 14,194 | 73,365 |
| Events that reload 2 icebergs or more at one price | 121 | 102 | 137 | 70 | 46 | 476 |
| FIFO errors after such an event (known limit) | 26 | 18 | 96 | 44 | 16 | 200 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-07-06 17:00:02 | 3597.7 | 1,789 | 0 | before the open |
| 2025-07-07 17:45:01 | 898.3 | 849 | 0 | before the open |
| 2025-07-08 17:45:04 | 895.2 | 1,184 | 0 | before the open |
| 2025-07-09 17:45:00 | 899.6 | 1,045 | 0 | before the open |
| 2025-07-10 17:45:00 | 899.6 | 4,560 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-07-07 | 2,339 | 0.773 | 0.0001 |
| 2025-07-08 | 2,339 | 0.803 | 0.0000 |
| 2025-07-09 | 2,339 | 0.867 | 0.0003 |
| 2025-07-10 | 2,339 | 0.877 | 0.0000 |
| 2025-07-11 | 2,339 | 0.877 | 0.0002 |
