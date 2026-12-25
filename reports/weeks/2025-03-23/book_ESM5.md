# Phase 3 book report: ESM5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-03-24: OK
- 2025-03-25: OK
- 2025-03-26: OK
- 2025-03-27: OK
- 2025-03-28: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.

| Time (New York) | Orders | Levels | Different levels |
|---|---:|---:|---:|
| 2025-03-23 20:00:00 | 9,323 | 1,303 | 0 |
| 2025-03-24 20:00:00 | 10,522 | 1,442 | 0 |
| 2025-03-25 20:00:00 | 10,904 | 1,518 | 0 |
| 2025-03-26 20:00:00 | 9,722 | 1,550 | 0 |
| 2025-03-27 20:00:00 | 9,663 | 1,586 | 0 |

## Messages, trades and queues

|  | 2025-03-24 | 2025-03-25 | 2025-03-26 | 2025-03-27 | 2025-03-28 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 7,110,051 | 6,447,528 | 9,085,179 | 13,463,723 | 13,764,020 | 49,870,501 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 415,318 | 329,672 | 463,922 | 528,725 | 592,127 | 2,329,764 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 0 | 0 | 0 |
| Filled resting orders | 931,159 | 735,251 | 1,023,174 | 1,144,315 | 1,307,787 | 5,141,686 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,520 | 1,391 | 2,947 | 2,814 | 3,118 | 12,790 |
| FIFO tests (orders ahead of the last fill) | 545,201 | 431,436 | 593,263 | 649,974 | 757,554 | 2,977,428 |
| skipped, cancelled by CME (self-match prevention) | 15,533 | 12,895 | 17,452 | 18,522 | 24,465 | 88,867 |
| Events that reload 2 icebergs or more at one price | 167 | 69 | 176 | 87 | 124 | 623 |
| FIFO errors after such an event (known limit) | 122 | 61 | 119 | 37 | 75 | 414 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-03-23 17:00:02 | 3597.9 | 2,890 | 0 | before the open |
| 2025-03-24 17:45:00 | 900.0 | 1,243 | 0 | before the open |
| 2025-03-25 17:45:00 | 899.9 | 1,241 | 0 | before the open |
| 2025-03-26 17:45:01 | 47.2 | 185 | 0 | before the open |
| 2025-03-26 17:50:57 | 542.1 | 4,968 | 0 | before the open |
| 2025-03-27 17:45:00 | 899.8 | 1,156 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-03-24 | 2,339 | 0.730 | 0.0000 |
| 2025-03-25 | 2,339 | 0.828 | 0.0003 |
| 2025-03-26 | 2,339 | 0.823 | 0.0013 |
| 2025-03-27 | 2,339 | 0.844 | 0.0000 |
| 2025-03-28 | 2,339 | 0.839 | 0.0000 |
