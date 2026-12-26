# Phase 3 book report: ESZ5

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2025-12-01: OK
- 2025-12-02: OK
- 2025-12-03: OK
- 2025-12-04: OK
- 2025-12-05: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2025-11-30 19:00:00 | 8,552 | 1,310 | 0 | 0 |
| 2025-12-01 19:00:00 | 9,702 | 1,305 | 0 | 0 |
| 2025-12-02 19:00:00 | 9,454 | 1,278 | 0 | 0 |
| 2025-12-03 19:00:00 | 9,884 | 1,274 | 0 | 0 |
| 2025-12-04 19:00:00 | 10,110 | 1,264 | 0 | 0 |

## Messages, trades and queues

|  | 2025-12-01 | 2025-12-02 | 2025-12-03 | 2025-12-04 | 2025-12-05 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 12,177,402 | 11,546,066 | 10,039,088 | 10,295,680 | 9,320,630 | 53,378,866 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 466,728 | 467,858 | 411,664 | 399,347 | 382,674 | 2,128,271 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 1 | 0 | 0 | 0 | 0 | 1 |
| Filled resting orders | 1,082,160 | 1,085,313 | 929,105 | 941,310 | 926,729 | 4,964,617 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 2,289 | 1,911 | 2,252 | 1,548 | 1,802 | 9,802 |
| FIFO tests (orders ahead of the last fill) | 646,334 | 648,084 | 544,634 | 569,587 | 571,379 | 2,980,018 |
| skipped, cancelled by CME (self-match prevention) | 18,134 | 17,025 | 16,685 | 15,941 | 16,608 | 84,393 |
| Events that reload 2 icebergs or more at one price | 80 | 81 | 123 | 81 | 91 | 456 |
| FIFO errors after such an event (known limit) | 48 | 18 | 35 | 11 | 39 | 151 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2025-11-30 17:45:00 | 899.8 | 1,007 | 0 | before the open |
| 2025-12-01 17:45:00 | 899.8 | 1,168 | 0 | before the open |
| 2025-12-02 17:48:15 | 704.1 | 574 | 0 | before the open |
| 2025-12-03 17:46:14 | 825.1 | 904 | 0 | before the open |
| 2025-12-04 17:45:03 | 896.7 | 1,076 | 0 | before the open |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2025-12-01 | 2,339 | 0.845 | 0.0000 |
| 2025-12-02 | 2,339 | 0.936 | 0.0000 |
| 2025-12-03 | 2,339 | 0.778 | 0.0017 |
| 2025-12-04 | 2,339 | 0.898 | 0.0004 |
| 2025-12-05 | 2,339 | 0.909 | 0.0014 |
