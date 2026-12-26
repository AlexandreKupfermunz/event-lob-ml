# Phase 3 book report: NQU5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-07-07: OK
- 2025-07-08: OK
- 2025-07-09: OK
- 2025-07-10: OK
- 2025-07-11: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.

| Time (New York) | Orders | Levels | Different levels |
|---|---:|---:|---:|
| 2025-07-06 20:00:00 | 2,590 | 1,557 | 0 |
| 2025-07-07 20:00:00 | 2,627 | 1,587 | 0 |
| 2025-07-08 20:00:00 | 2,715 | 1,570 | 0 |
| 2025-07-09 20:00:00 | 2,842 | 1,641 | 0 |
| 2025-07-10 20:00:00 | 2,615 | 1,484 | 0 |

## Messages, trades and queues

|  | 2025-07-07 | 2025-07-08 | 2025-07-09 | 2025-07-10 | 2025-07-11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 11,544,894 | 10,380,808 | 9,766,347 | 8,752,659 | 10,980,064 | 51,424,772 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 306,102 | 271,444 | 281,007 | 247,827 | 292,585 | 1,398,965 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 2 | 1 | 2 | 3 | 2 | 10 |
| Filled resting orders | 421,967 | 385,884 | 405,587 | 351,006 | 412,124 | 1,976,568 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,052 | 837 | 1,228 | 922 | 804 | 4,843 |
| FIFO tests (orders ahead of the last fill) | 127,432 | 125,659 | 135,502 | 114,004 | 131,004 | 633,601 |
| skipped, cancelled by CME (self-match prevention) | 3,823 | 3,073 | 2,892 | 2,195 | 2,880 | 14,863 |
| Events that reload 2 icebergs or more at one price | 27 | 11 | 25 | 4 | 11 | 78 |
| FIFO errors after such an event (known limit) | 6 | 0 | 0 | 0 | 0 | 6 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-07-06 17:42:27 | 1052.6 | 719 | 0 | before the open |
| 2025-07-07 17:45:00 | 899.8 | 1,058 | 0 | before the open |
| 2025-07-08 17:56:59 | 180.9 | 238 | 0 | before the open |
| 2025-07-09 17:51:38 | 501.1 | 559 | 0 | before the open |
| 2025-07-10 17:46:59 | 57.0 | 44 | 0 | before the open |
| 2025-07-10 17:47:56 | 723.1 | 1,540 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-07-07 | 2,339 | 0.651 | 0.0001 |
| 2025-07-08 | 2,339 | 0.746 | 0.0001 |
| 2025-07-09 | 2,339 | 0.757 | 0.0001 |
| 2025-07-10 | 2,339 | 0.761 | 0.0011 |
| 2025-07-11 | 2,339 | 0.760 | 0.0000 |
