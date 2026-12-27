# Phase 3 book report: ESM6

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
| 2026-06-08 20:00:00 | 7,790 | 1,609 | 0 | 0 |
| 2026-06-09 20:00:00 | 7,255 | 1,578 | 0 | 0 |
| 2026-06-10 20:00:00 | 7,685 | 1,638 | 0 | 0 |
| 2026-06-11 20:00:00 | 6,973 | 1,512 | 0 | 0 |

## Messages, trades and queues

|  | 2026-06-08 | 2026-06-09 | 2026-06-10 | 2026-06-11 | 2026-06-12 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 17,064,665 | 23,232,447 | 21,321,268 | 20,171,065 | 14,516,101 | 96,305,546 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 622,192 | 905,150 | 737,711 | 785,827 | 571,330 | 3,622,210 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 1 | 1 | 0 | 2 |
| Filled resting orders | 1,341,542 | 1,874,855 | 1,375,161 | 1,489,315 | 1,017,334 | 7,098,207 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 3,967 | 6,667 | 5,284 | 4,233 | 2,188 | 22,339 |
| FIFO tests (orders ahead of the last fill) | 748,526 | 1,005,667 | 667,999 | 733,387 | 475,417 | 3,630,996 |
| skipped, cancelled by CME (self-match prevention) | 16,397 | 18,604 | 14,703 | 17,156 | 18,485 | 85,345 |
| Events that reload 2 icebergs or more at one price | 175 | 468 | 330 | 335 | 107 | 1,415 |
| FIFO errors after such an event (known limit) | 24 | 46 | 32 | 28 | 8 | 138 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-06-08 17:45:01 | 898.9 | 1,013 | 0 | before the open |
| 2026-06-09 17:45:16 | 1.4 | 2 | 0 | before the open |
| 2026-06-09 17:45:20 | 0.8 | 1 | 0 | before the open |
| 2026-06-09 17:45:30 | 870.0 | 2,057 | 0 | before the open |
| 2026-06-10 08:30:01 | 5.0 | 1,978 | 0 | pause, ended by an auction |
| 2026-06-10 17:45:03 | 896.6 | 1,733 | 0 | before the open |
| 2026-06-11 17:50:40 | 7.4 | 2 | 0 | before the open |
| 2026-06-11 17:56:47 | 192.9 | 856 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-06-08 | 2,339 | 0.898 | 0.0000 |
| 2026-06-09 | 2,339 | 0.737 | 0.0011 |
| 2026-06-10 | 2,339 | 0.799 | 0.0021 |
| 2026-06-11 | 2,339 | 0.693 | 0.0008 |
| 2026-06-12 | 2,339 | 0.670 | 0.0030 |
