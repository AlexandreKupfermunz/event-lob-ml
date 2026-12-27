# Phase 3 book report: NQM6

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
| 2026-04-20 20:00:00 | 2,541 | 1,593 | 0 | 0 |
| 2026-04-21 20:00:00 | 2,449 | 1,532 | 0 | 0 |
| 2026-04-22 20:00:00 | 2,691 | 1,695 | 0 | 0 |
| 2026-04-23 20:00:00 | 2,734 | 1,719 | 0 | 0 |

## Messages, trades and queues

|  | 2026-04-20 | 2026-04-21 | 2026-04-22 | 2026-04-23 | 2026-04-24 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 17,011,983 | 20,001,990 | 15,795,131 | 22,938,994 | 20,311,267 | 96,059,365 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 314,795 | 398,407 | 332,288 | 436,493 | 363,146 | 1,845,129 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 6 | 4 | 3 | 1 | 14 |
| Filled resting orders | 430,255 | 546,436 | 457,806 | 582,041 | 484,430 | 2,500,968 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,245 | 2,001 | 1,272 | 1,474 | 983 | 6,975 |
| FIFO tests (orders ahead of the last fill) | 126,930 | 162,446 | 137,031 | 159,775 | 132,906 | 719,088 |
| skipped, cancelled by CME (self-match prevention) | 3,078 | 4,788 | 2,922 | 4,304 | 2,737 | 17,829 |
| Events that reload 2 icebergs or more at one price | 33 | 53 | 49 | 44 | 22 | 201 |
| FIFO errors after such an event (known limit) | 1 | 0 | 2 | 1 | 0 | 4 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-04-20 17:45:00 | 233.0 | 153 | 0 | before the open |
| 2026-04-20 17:56:35 | 204.2 | 95 | 0 | before the open |
| 2026-04-21 09:30:00 | 5.0 | 2,983 | 0 | pause, ended by an auction |
| 2026-04-21 16:09:45 | 5.0 | 3,028 | 0 | pause, ended by an auction |
| 2026-04-21 17:45:01 | 898.2 | 389 | 0 | before the open |
| 2026-04-22 17:45:00 | 899.5 | 430 | 0 | before the open |
| 2026-04-23 17:45:00 | 899.8 | 387 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-04-20 | 2,339 | 0.532 | 0.0006 |
| 2026-04-21 | 2,339 | 0.444 | 0.0017 |
| 2026-04-22 | 2,339 | 0.645 | 0.0001 |
| 2026-04-23 | 2,339 | 0.478 | 0.0016 |
| 2026-04-24 | 2,339 | 0.547 | 0.0002 |
