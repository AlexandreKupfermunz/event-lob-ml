# Phase 3 book report: NQH6

Written by `scripts/build_book.py`. Do not edit by hand.

## Verdict

- 2026-03-02: OK
- 2026-03-03: OK
- 2026-03-04: OK
- 2026-03-05: OK
- 2026-03-06: OK

## Equality with the 00:00 UTC snapshots

Every price level, every order, every size, in queue order.
Old place: same orders and sizes, but the snapshot left an iceberg at its place from
before its reload. The fills prove that it went to the back. We keep our queue.

| Time (New York) | Orders | Levels | Different levels | Old place |
|---|---:|---:|---:|---:|
| 2026-03-02 19:00:00 | 2,674 | 1,680 | 0 | 0 |
| 2026-03-03 19:00:00 | 2,041 | 1,351 | 0 | 0 |
| 2026-03-04 19:00:00 | 2,102 | 1,381 | 0 | 0 |
| 2026-03-05 19:00:00 | 2,287 | 1,518 | 0 | 0 |

## Messages, trades and queues

|  | 2026-03-02 | 2026-03-03 | 2026-03-04 | 2026-03-05 | 2026-03-06 | Total |
|---|---:|---:|---:|---:|---:|---:|
| CME events | 21,533,097 | 28,921,031 | 23,496,086 | 27,578,578 | 27,192,654 | 128,721,446 |
| Impossible messages (unknown order, negative size...) | 0 | 0 | 0 | 0 | 0 | 0 |
| Depth change different from the volumes | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an aggressor | 427,229 | 532,722 | 428,743 | 496,162 | 473,009 | 2,357,865 |
| Trades at a price better than the best price | 0 | 0 | 0 | 0 | 0 | 0 |
| Trades with an order that arrived in the same event | 4 | 8 | 1 | 2 | 3 | 18 |
| Filled resting orders | 542,776 | 645,012 | 540,265 | 618,224 | 581,216 | 2,927,493 |
| Fills that do not fit the book | 0 | 0 | 0 | 0 | 0 | 0 |
| Fills larger than the visible size (icebergs) | 1,384 | 2,241 | 1,345 | 1,514 | 1,285 | 7,769 |
| FIFO tests (orders ahead of the last fill) | 126,734 | 123,705 | 120,973 | 133,893 | 118,449 | 623,754 |
| skipped, cancelled by CME (self-match prevention) | 4,054 | 5,019 | 3,370 | 5,084 | 4,604 | 22,131 |
| Events that reload 2 icebergs or more at one price | 35 | 25 | 30 | 49 | 36 | 175 |
| FIFO errors after such an event (known limit) | 3 | 1 | 2 | 2 | 1 | 9 |
| **FIFO errors without explanation** | 0 | 0 | 0 | 0 | 0 | 0 |

## Crossed book

Crossed: best bid at or above best ask, after the end of an event.
Trades: trades with an aggressor while the book is crossed. 0 is expected.

| Start (New York) | Seconds | Events | Trades | Reason |
|---|---:|---:|---:|---:|
| 2026-03-02 17:54:36 | 323.1 | 337 | 0 | before the open |
| 2026-03-03 17:55:07 | 292.5 | 107 | 0 | before the open |
| 2026-03-04 17:46:01 | 457.8 | 46 | 0 | before the open |
| 2026-03-04 17:53:59 | 360.9 | 433 | 0 | before the open |
| 2026-03-05 17:54:05 | 4.3 | 1 | 0 | before the open |
| 2026-03-05 17:59:18 | 41.4 | 48 | 0 | before the open |
| 2026-03-06 08:30:01 | 5.0 | 4,741 | 0 | pause, ended by an auction |

## OFI and mid price, 9:30 to 16:00 ET

R2 of a linear regression, windows of 10 seconds.
Same window: a check of the OFI, not a prediction. Next window: what could predict.

| Session | Windows | R2 same window | R2 next window |
|---|---:|---:|---:|
| 2026-03-02 | 2,339 | 0.455 | 0.0012 |
| 2026-03-03 | 2,339 | 0.481 | 0.0035 |
| 2026-03-04 | 2,339 | 0.473 | 0.0003 |
| 2026-03-05 | 2,339 | 0.503 | 0.0063 |
| 2026-03-06 | 2,339 | 0.438 | 0.0020 |
