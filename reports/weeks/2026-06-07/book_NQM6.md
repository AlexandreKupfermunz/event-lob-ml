# Phase 3 book report: NQM6

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2026-06-08: OK
- 2026-06-09: OK
- 2026-06-10: OK
- 2026-06-11: OK
- 2026-06-12: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2026-06-08 20:00:00 | 2,598 | 1,810 | 0 | 0 |
| 2026-06-09 20:00:00 | 1,956 | 1,462 | 0 | 0 |
| 2026-06-10 20:00:00 | 1,911 | 1,440 | 0 | 0 |
| 2026-06-11 20:00:00 | 1,656 | 1,211 | 0 | 0 |

## Messages, trades and queues

|  | 2026-06-08 | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 33,552,015 | 42,814,930 | 31,699,369 | 29,918,417 | 19,292,579 | 157,277,310 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 570,589 | 773,439 | 565,794 | 513,842 | 315,939 | 2,739,603 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 2 | 2 | 3 | 4 | 1 | 12 |
| Filled resting orders | 722,643 | 977,439 | 686,334 | 622,159 | 380,024 | 3,388,599 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,736 | 3,510 | 2,510 | 2,330 | 1,517 | 12,603 |
| FIFO tests (orders ahead of the last fill) | 164,121 | 217,784 | 130,190 | 117,682 | 71,114 | 700,891 |
| skipped, cancelled by CME (self-match prevention) | 3,729 | 4,123 | 2,414 | 2,154 | 1,313 | 13,733 |
| Events that reload 2 icebergs or more at one price | 97 | 225 | 114 | 88 | 39 | 563 |
| FIFO errors after such an event (known limit) | 1 | 11 | 3 | 0 | 3 | 18 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-06-08 17:57:15 | 164.9 | 102 | 0 | before the open |
| 2026-06-09 12:38:16 | 5.0 | 1,049 | 0 | pause, ended by an auction |
| 2026-06-09 12:38:21 | 5.0 | 1,142 | 0 | pause, ended by an auction |
| 2026-06-09 17:46:19 | 820.7 | 518 | 0 | before the open |
| 2026-06-10 08:30:01 | 5.0 | 617 | 0 | pause, ended by an auction |
| 2026-06-10 16:05:42 | 5.0 | 643 | 0 | pause, ended by an auction |
| 2026-06-10 17:45:00 | 18.8 | 22 | 0 | before the open |
| 2026-06-10 17:53:52 | 367.8 | 140 | 0 | before the open |
| 2026-06-10 19:41:30 | 5.0 | 793 | 0 | pause, ended by an auction |
| 2026-06-11 09:30:00 | 5.0 | 1,993 | 0 | pause, ended by an auction |
| 2026-06-11 09:30:05 | 5.0 | 690 | 0 | pause, ended by an auction |
| 2026-06-11 17:55:04 | 295.6 | 440 | 0 | before the open |
| 2026-06-12 09:40:42 | 5.0 | 2,567 | 0 | pause, ended by an auction |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-06-08 | 2,339 | 0.574 | 0.0065 |
| 2026-06-09 | 2,339 | 0.549 | 0.0015 |
| 2026-06-10 | 2,339 | 0.546 | 0.0005 |
| 2026-06-11 | 2,339 | 0.412 | 0.0030 |
| 2026-06-12 | 2,339 | 0.424 | 0.0057 |
