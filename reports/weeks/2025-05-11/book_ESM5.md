# Phase 3 book report: ESM5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-05-12: OK
- 2025-05-13: OK
- 2025-05-14: OK
- 2025-05-15: OK
- 2025-05-16: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.

| Time (New York) | Orders | Levels | Different levels |
|---|---:|---:|---:|
| 2025-05-11 20:00:00 | 6,327 | 1,643 | 0 |
| 2025-05-12 20:00:00 | 7,587 | 1,581 | 0 |
| 2025-05-13 20:00:00 | 7,798 | 1,605 | 0 |
| 2025-05-14 20:00:00 | 7,334 | 1,567 | 0 |
| 2025-05-15 20:00:00 | 7,729 | 1,593 | 0 |

## Messages, trades and queues

|  | 2025-05-12 | 2025-05-13 | 2025-05-14 | 2025-05-15 | 2025-05-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 11,295,941 | 8,692,264 | 8,565,219 | 9,736,979 | 7,491,592 | 45,781,995 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 564,427 | 410,624 | 404,871 | 414,974 | 344,653 | 2,139,549 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 0 | 0 | 0 |
| Filled resting orders | 1,186,035 | 911,999 | 838,780 | 900,507 | 771,785 | 4,609,106 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 4,451 | 2,538 | 2,664 | 3,075 | 2,161 | 14,889 |
| FIFO tests (orders ahead of the last fill) | 657,181 | 529,697 | 460,785 | 514,999 | 455,356 | 2,618,018 |
| skipped, cancelled by CME (self-match prevention) | 20,759 | 17,334 | 14,667 | 17,726 | 17,782 | 88,268 |
| Events that reload 2 icebergs or more at one price | 249 | 98 | 104 | 89 | 76 | 616 |
| FIFO errors after such an event (known limit) | 112 | 65 | 28 | 35 | 34 | 274 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-05-11 17:15:00 | 2699.8 | 5,887 | 0 | before the open |
| 2025-05-12 17:45:48 | 851.9 | 1,012 | 0 | before the open |
| 2025-05-13 08:30:01 | 5.0 | 2,611 | 0 | pause, ended by an auction |
| 2025-05-13 17:45:00 | 899.3 | 1,821 | 0 | before the open |
| 2025-05-14 17:45:00 | 899.5 | 1,503 | 0 | before the open |
| 2025-05-15 17:45:00 | 899.7 | 1,526 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-05-12 | 2,339 | 0.783 | 0.0030 |
| 2025-05-13 | 2,339 | 0.866 | 0.0001 |
| 2025-05-14 | 2,339 | 0.754 | 0.0006 |
| 2025-05-15 | 2,339 | 0.659 | 0.0000 |
| 2025-05-16 | 2,339 | 0.767 | 0.0003 |
