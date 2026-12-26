# Phase 3 book report: NQH5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-02-03: OK
- 2025-02-04: OK
- 2025-02-05: OK
- 2025-02-06: OK
- 2025-02-07: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-02-02 19:00:00 | 2,090 | 1,341 | 0 | 0 |
| 2025-02-03 19:00:00 | 2,277 | 1,378 | 0 | 0 |
| 2025-02-04 19:00:00 | 2,438 | 1,445 | 0 | 0 |
| 2025-02-05 19:00:00 | 2,547 | 1,471 | 0 | 0 |
| 2025-02-06 19:00:00 | 2,598 | 1,454 | 0 | 0 |

## Messages, trades and queues

|  | 2025-02-03 | 2025-02-04 | 2025-02-05 | 2025-02-06 | 2025-02-07 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 20,030,151 | 13,300,348 | 11,872,335 | 11,287,346 | 16,422,496 | 72,912,676 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 521,753 | 345,647 | 343,842 | 309,264 | 415,213 | 1,935,719 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 4 | 2 | 4 | 1 | 3 | 14 |
| Filled resting orders | 665,672 | 452,977 | 454,058 | 406,326 | 546,032 | 2,525,065 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,253 | 664 | 960 | 583 | 995 | 4,455 |
| FIFO tests (orders ahead of the last fill) | 156,232 | 117,287 | 120,868 | 108,409 | 143,584 | 646,380 |
| skipped, cancelled by CME (self-match prevention) | 4,157 | 1,660 | 1,823 | 1,743 | 3,729 | 13,112 |
| Events that reload 2 icebergs or more at one price | 41 | 13 | 21 | 18 | 11 | 104 |
| FIFO errors after such an event (known limit) | 34 | 1 | 0 | 0 | 1 | 36 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-02-02 17:03:33 | 1.0 | 1 | 0 | before the open |
| 2025-02-02 17:03:47 | 0.9 | 1 | 0 | before the open |
| 2025-02-02 17:04:09 | 80.8 | 7 | 0 | before the open |
| 2025-02-02 17:05:51 | 3249.2 | 1,116 | 0 | before the open |
| 2025-02-02 18:00:00 | 10.0 | 454 | 0 | pause, ended by an auction |
| 2025-02-02 18:00:10 | 10.0 | 1,971 | 0 | pause, ended by an auction |
| 2025-02-02 18:00:25 | 10.0 | 2,177 | 0 | pause, ended by an auction |
| 2025-02-03 17:47:17 | 18.7 | 4 | 0 | before the open |
| 2025-02-03 17:50:32 | 567.1 | 236 | 0 | before the open |
| 2025-02-04 17:49:13 | 646.2 | 230 | 0 | before the open |
| 2025-02-05 17:45:01 | 0.8 | 5 | 0 | before the open |
| 2025-02-05 17:45:35 | 865.0 | 277 | 0 | before the open |
| 2025-02-06 16:01:00 | 5.0 | 2,779 | 0 | pause, ended by an auction |
| 2025-02-06 17:52:37 | 442.5 | 306 | 0 | before the open |
| 2025-02-07 10:00:00 | 5.0 | 1,518 | 0 | pause, ended by an auction |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-02-03 | 2,339 | 0.674 | 0.0003 |
| 2025-02-04 | 2,339 | 0.692 | 0.0022 |
| 2025-02-05 | 2,339 | 0.745 | 0.0004 |
| 2025-02-06 | 2,339 | 0.729 | 0.0000 |
| 2025-02-07 | 2,339 | 0.520 | 0.0000 |
