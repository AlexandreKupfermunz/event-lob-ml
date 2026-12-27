# Phase 3 book report: ESM6

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2026-04-20: OK
- 2026-04-21: OK
- 2026-04-22: OK
- 2026-04-23: OK
- 2026-04-24: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2026-04-20 20:00:00 | 8,478 | 1,726 | 0 | 0 |
| 2026-04-21 20:00:00 | 7,448 | 1,697 | 0 | 0 |
| 2026-04-22 20:00:00 | 8,342 | 1,716 | 0 | 0 |
| 2026-04-23 20:00:00 | 7,924 | 1,752 | 0 | 0 |

## Messages, trades and queues

|  | 2026-04-20 | 2026-04-21 | 2026-04-22 | 2026-04-23 | 2026-04-24 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 10,917,749 | 14,003,219 | 9,806,328 | 14,811,272 | 12,472,156 | 62,010,724 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 396,496 | 564,057 | 371,310 | 616,103 | 449,600 | 2,397,566 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 1 | 0 | 1 | 0 | 0 | 2 |
| Filled resting orders | 888,512 | 1,281,566 | 845,278 | 1,352,295 | 1,017,646 | 5,385,297 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,575 | 3,975 | 2,014 | 4,530 | 3,319 | 16,413 |
| FIFO tests (orders ahead of the last fill) | 517,624 | 747,285 | 496,332 | 765,518 | 591,528 | 3,118,287 |
| skipped, cancelled by CME (self-match prevention) | 15,661 | 16,294 | 13,157 | 16,207 | 13,757 | 75,076 |
| Events that reload 2 icebergs or more at one price | 126 | 175 | 152 | 353 | 150 | 956 |
| FIFO errors after such an event (known limit) | 45 | 54 | 26 | 101 | 16 | 242 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-04-20 17:45:30 | 870.0 | 997 | 0 | before the open |
| 2026-04-21 17:45:00 | 899.5 | 1,686 | 0 | before the open |
| 2026-04-22 17:45:00 | 899.8 | 1,420 | 0 | before the open |
| 2026-04-23 17:45:00 | 899.5 | 3,902 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-04-20 | 2,339 | 0.752 | 0.0003 |
| 2026-04-21 | 2,339 | 0.713 | 0.0004 |
| 2026-04-22 | 2,339 | 0.827 | 0.0000 |
| 2026-04-23 | 2,339 | 0.604 | 0.0013 |
| 2026-04-24 | 2,339 | 0.704 | 0.0033 |
