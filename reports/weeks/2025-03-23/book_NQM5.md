# Phase 3 book report: NQM5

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
| 2025-03-23 20:00:00 | 2,431 | 1,380 | 0 |
| 2025-03-24 20:00:00 | 2,568 | 1,425 | 0 |
| 2025-03-25 20:00:00 | 2,549 | 1,437 | 0 |
| 2025-03-26 20:00:00 | 2,611 | 1,475 | 0 |
| 2025-03-27 20:00:00 | 2,420 | 1,425 | 0 |

## Messages, trades and queues

|  | 2025-03-24 | 2025-03-25 | 2025-03-26 | 2025-03-27 | 2025-03-28 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 11,538,354 | 11,294,332 | 15,783,139 | 19,713,415 | 19,453,519 | 77,782,759 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 347,058 | 305,042 | 400,440 | 424,536 | 467,103 | 1,944,179 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 1 | 2 | 3 | 1 | 1 | 8 |
| Filled resting orders | 490,989 | 417,783 | 559,121 | 572,348 | 633,476 | 2,673,717 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,395 | 928 | 752 | 1,029 | 1,188 | 5,292 |
| FIFO tests (orders ahead of the last fill) | 157,336 | 124,778 | 174,550 | 161,182 | 181,636 | 799,482 |
| skipped, cancelled by CME (self-match prevention) | 3,718 | 2,787 | 4,264 | 3,505 | 5,024 | 19,298 |
| Events that reload 2 icebergs or more at one price | 29 | 15 | 17 | 22 | 32 | 115 |
| FIFO errors after such an event (known limit) | 5 | 0 | 0 | 0 | 0 | 5 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-03-23 17:45:01 | 899.0 | 858 | 0 | before the open |
| 2025-03-24 17:45:00 | 899.9 | 876 | 0 | before the open |
| 2025-03-25 17:46:05 | 835.0 | 866 | 0 | before the open |
| 2025-03-26 17:45:00 | 899.6 | 955 | 0 | before the open |
| 2025-03-27 17:48:20 | 699.4 | 657 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-03-24 | 2,339 | 0.648 | 0.0010 |
| 2025-03-25 | 2,339 | 0.700 | 0.0008 |
| 2025-03-26 | 2,339 | 0.689 | 0.0005 |
| 2025-03-27 | 2,339 | 0.692 | 0.0001 |
| 2025-03-28 | 2,339 | 0.682 | 0.0006 |
