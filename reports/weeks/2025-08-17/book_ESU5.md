# Phase 3 book report: ESU5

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
| 2025-08-17 20:00:00 | 8,822 | 1,483 | 0 | 0 |
| 2025-08-18 20:00:00 | 8,744 | 1,481 | 0 | 1 |
| 2025-08-19 20:00:00 | 8,507 | 1,489 | 0 | 0 |
| 2025-08-20 20:00:00 | 8,482 | 1,470 | 0 | 0 |
| 2025-08-21 20:00:00 | 8,973 | 1,468 | 0 | 0 |

## Messages, trades and queues

|  | 2025-08-18 | 2025-08-19 | 2025-08-20 | 2025-08-21 | 2025-08-22 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 6,402,802 | 7,792,938 | 10,572,319 | 10,019,686 | 10,460,938 | 45,248,683 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 259,030 | 350,139 | 497,734 | 398,656 | 471,926 | 1,977,485 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 2 | 0 | 0 | 0 | 1 | 3 |
| Filled resting orders | 592,259 | 824,118 | 1,125,536 | 890,104 | 1,004,036 | 4,436,053 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 886 | 1,601 | 1,832 | 1,386 | 1,899 | 7,604 |
| FIFO tests (orders ahead of the last fill) | 356,649 | 506,275 | 671,520 | 524,821 | 568,264 | 2,627,529 |
| skipped, cancelled by CME (self-match prevention) | 15,529 | 21,709 | 28,982 | 21,373 | 25,796 | 113,389 |
| Events that reload 2 icebergs or more at one price | 55 | 53 | 76 | 102 | 124 | 410 |
| FIFO errors after such an event (known limit) | 34 | 25 | 60 | 142 | 12 | 273 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-08-17 17:29:08 | 1.1 | 1 | 0 | before the open |
| 2025-08-17 17:43:23 | 2.1 | 3 | 0 | before the open |
| 2025-08-17 17:45:00 | 899.4 | 1,052 | 0 | before the open |
| 2025-08-18 17:45:00 | 899.4 | 872 | 0 | before the open |
| 2025-08-19 17:45:00 | 900.0 | 1,269 | 0 | before the open |
| 2025-08-20 17:45:09 | 890.2 | 797 | 0 | before the open |
| 2025-08-21 17:45:01 | 898.9 | 877 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-08-18 | 2,339 | 0.870 | 0.0002 |
| 2025-08-19 | 2,339 | 0.889 | 0.0002 |
| 2025-08-20 | 2,339 | 0.842 | 0.0001 |
| 2025-08-21 | 2,339 | 0.831 | 0.0010 |
| 2025-08-22 | 2,339 | 0.459 | 0.0012 |
