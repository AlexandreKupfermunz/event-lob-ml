# Phase 3 book report: NQH6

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
| 2026-01-12 19:00:00 | 2,632 | 1,518 | 0 |
| 2026-01-13 19:00:00 | 2,515 | 1,471 | 0 |
| 2026-01-14 19:00:00 | 2,627 | 1,538 | 0 |
| 2026-01-15 19:00:00 | 2,634 | 1,510 | 0 |

## Messages, trades and queues

|  | 2026-01-12 | 2026-01-13 | 2026-01-14 | 2026-01-15 | 2026-01-16 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 12,994,077 | 18,019,366 | 20,204,897 | 17,894,159 | 15,040,134 | 84,152,633 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 286,682 | 358,422 | 423,552 | 386,302 | 312,659 | 1,767,617 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 5 | 4 | 9 | 2 | 3 | 23 |
| Filled resting orders | 402,321 | 511,264 | 584,125 | 534,491 | 440,408 | 2,472,609 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 639 | 763 | 1,672 | 1,124 | 937 | 5,135 |
| FIFO tests (orders ahead of the last fill) | 127,152 | 166,036 | 173,872 | 160,929 | 139,404 | 767,393 |
| skipped, cancelled by CME (self-match prevention) | 2,170 | 3,218 | 4,046 | 3,105 | 2,855 | 15,394 |
| Events that reload 2 icebergs or more at one price | 42 | 67 | 74 | 35 | 23 | 241 |
| FIFO errors after such an event (known limit) | 2 | 4 | 6 | 0 | 1 | 13 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-01-12 17:55:00 | 299.4 | 314 | 0 | before the open |
| 2026-01-13 17:55:10 | 289.8 | 83 | 0 | before the open |
| 2026-01-14 17:57:58 | 121.9 | 95 | 0 | before the open |
| 2026-01-15 17:45:01 | 898.8 | 382 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-01-12 | 2,339 | 0.732 | 0.0018 |
| 2026-01-13 | 2,339 | 0.690 | 0.0002 |
| 2026-01-14 | 2,339 | 0.608 | 0.0001 |
| 2026-01-15 | 2,339 | 0.697 | 0.0001 |
| 2026-01-16 | 2,339 | 0.811 | 0.0012 |
