# Phase 3 book report: NQM5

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
| 2025-05-11 20:00:00 | 2,312 | 1,448 | 0 |
| 2025-05-12 20:00:00 | 2,334 | 1,446 | 0 |
| 2025-05-13 20:00:00 | 2,519 | 1,536 | 0 |
| 2025-05-14 20:00:00 | 2,467 | 1,494 | 0 |
| 2025-05-15 20:00:00 | 2,286 | 1,421 | 0 |

## Messages, trades and queues

|  | 2025-05-12 | 2025-05-13 | 2025-05-14 | 2025-05-15 | 2025-05-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 14,514,133 | 11,339,074 | 12,778,509 | 13,136,650 | 9,662,464 | 61,430,830 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 434,079 | 347,031 | 342,189 | 366,385 | 280,501 | 1,770,185 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 1 | 1 | 1 | 4 | 0 | 7 |
| Filled resting orders | 575,526 | 470,370 | 455,155 | 488,449 | 372,104 | 2,361,604 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 985 | 917 | 917 | 1,054 | 732 | 4,605 |
| FIFO tests (orders ahead of the last fill) | 153,866 | 133,501 | 124,060 | 133,649 | 101,708 | 646,784 |
| skipped, cancelled by CME (self-match prevention) | 4,197 | 2,999 | 3,328 | 3,207 | 2,306 | 16,037 |
| Events that reload 2 icebergs or more at one price | 18 | 20 | 16 | 30 | 2 | 86 |
| FIFO errors after such an event (known limit) | 0 | 0 | 0 | 0 | 5 | 5 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-05-11 17:00:30 | 3569.9 | 1,231 | 0 | before the open |
| 2025-05-12 17:49:35 | 624.6 | 565 | 0 | before the open |
| 2025-05-13 17:45:01 | 123.3 | 115 | 0 | before the open |
| 2025-05-13 17:47:09 | 399.1 | 394 | 0 | before the open |
| 2025-05-13 17:53:49 | 370.7 | 401 | 0 | before the open |
| 2025-05-14 17:55:00 | 299.9 | 243 | 0 | before the open |
| 2025-05-15 17:45:00 | 899.9 | 738 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-05-12 | 2,339 | 0.746 | 0.0010 |
| 2025-05-13 | 2,339 | 0.732 | 0.0009 |
| 2025-05-14 | 2,339 | 0.652 | 0.0001 |
| 2025-05-15 | 2,339 | 0.766 | 0.0003 |
| 2025-05-16 | 2,339 | 0.765 | 0.0001 |
