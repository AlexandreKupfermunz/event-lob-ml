# Phase 3 book report: ESH6

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2026-01-12: OK
- 2026-01-13: OK
- 2026-01-14: OK
- 2026-01-15: OK
- 2026-01-16: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.

| Time (New York) | Orders | Levels | Different levels |
|---|---:|---:|---:|
| 2026-01-12 19:00:00 | 10,117 | 1,169 | 0 |
| 2026-01-13 19:00:00 | 9,106 | 1,157 | 0 |
| 2026-01-14 19:00:00 | 8,389 | 1,189 | 0 |
| 2026-01-15 19:00:00 | 9,044 | 1,171 | 0 |

## Messages, trades and queues

|  | 2026-01-12 | 2026-01-13 | 2026-01-14 | 2026-01-15 | 2026-01-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 6,664,530 | 10,091,545 | 14,229,649 | 10,614,468 | 8,780,419 | 50,380,611 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 303,160 | 416,943 | 554,684 | 396,241 | 371,493 | 2,042,521 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 1 | 0 | 1 |
| Filled resting orders | 689,367 | 954,211 | 1,269,761 | 913,721 | 864,598 | 4,691,658 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,375 | 1,955 | 2,607 | 1,575 | 1,728 | 9,240 |
| FIFO tests (orders ahead of the last fill) | 407,637 | 565,485 | 749,446 | 541,613 | 519,072 | 2,783,253 |
| skipped, cancelled by CME (self-match prevention) | 13,497 | 16,565 | 21,173 | 14,297 | 16,196 | 81,728 |
| Events that reload 2 icebergs or more at one price | 71 | 139 | 80 | 77 | 71 | 438 |
| FIFO errors after such an event (known limit) | 26 | 21 | 24 | 17 | 14 | 102 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-01-12 17:45:13 | 886.3 | 1,715 | 0 | before the open |
| 2026-01-13 17:45:01 | 898.5 | 854 | 0 | before the open |
| 2026-01-14 17:45:01 | 898.9 | 810 | 0 | before the open |
| 2026-01-15 17:51:00 | 540.0 | 1,102 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-01-12 | 2,339 | 0.824 | 0.0007 |
| 2026-01-13 | 2,339 | 0.832 | 0.0074 |
| 2026-01-14 | 2,339 | 0.775 | 0.0003 |
| 2026-01-15 | 2,339 | 0.804 | 0.0017 |
| 2026-01-16 | 2,339 | 0.912 | 0.0003 |
