# Phase 3 book report: ESH5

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
| 2025-02-02 19:00:00 | 7,127 | 1,490 | 0 | 0 |
| 2025-02-03 19:00:00 | 8,980 | 1,322 | 0 | 0 |
| 2025-02-04 19:00:00 | 9,262 | 1,287 | 0 | 0 |
| 2025-02-05 19:00:00 | 10,069 | 1,325 | 0 | 0 |
| 2025-02-06 19:00:00 | 10,093 | 1,306 | 0 | 0 |

## Messages, trades and queues

|  | 2025-02-03 | 2025-02-04 | 2025-02-05 | 2025-02-06 | 2025-02-07 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 14,115,489 | 9,270,931 | 8,536,100 | 7,180,512 | 11,113,473 | 50,216,505 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 891,509 | 441,263 | 377,302 | 360,574 | 605,085 | 2,675,733 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 0 | 0 | 0 | 0 | 0 | 0 |
| Filled resting orders | 1,808,751 | 971,985 | 836,353 | 808,980 | 1,283,753 | 5,709,822 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 3,711 | 1,786 | 1,623 | 1,892 | 2,716 | 11,728 |
| FIFO tests (orders ahead of the last fill) | 964,590 | 558,857 | 485,307 | 473,323 | 715,466 | 3,197,543 |
| skipped, cancelled by CME (self-match prevention) | 28,211 | 14,930 | 14,013 | 13,017 | 19,960 | 90,131 |
| Events that reload 2 icebergs or more at one price | 207 | 64 | 64 | 129 | 142 | 606 |
| FIFO errors after such an event (known limit) | 101 | 12 | 8 | 56 | 12 | 189 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-02-02 17:00:10 | 3589.9 | 8,299 | 0 | before the open |
| 2025-02-03 17:45:00 | 899.6 | 2,201 | 0 | before the open |
| 2025-02-04 17:51:35 | 8.2 | 4 | 0 | before the open |
| 2025-02-04 17:51:48 | 192.3 | 90 | 0 | before the open |
| 2025-02-04 17:55:45 | 254.4 | 411 | 0 | before the open |
| 2025-02-05 17:45:00 | 900.0 | 933 | 0 | before the open |
| 2025-02-06 17:45:08 | 891.3 | 890 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-02-03 | 2,339 | 0.653 | 0.0001 |
| 2025-02-04 | 2,339 | 0.765 | 0.0025 |
| 2025-02-05 | 2,339 | 0.759 | 0.0007 |
| 2025-02-06 | 2,339 | 0.807 | 0.0009 |
| 2025-02-07 | 2,339 | 0.668 | 0.0003 |
