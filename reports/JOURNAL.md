# Project journal

## 2026-12-20: Market choice and phase 0

### Decisions
- **Traded market (target): NQ, CME futures.** L3 data (`mbo` schema, Databento `GLBX.MDP3`).
- **Lead-lag inputs:** ES (`trades` or `mbp-1`, price to estimate), BTCUSDT perp Binance and Bybit (trades, free).
- **BTC is no longer a traded market.** Main reason: costs.
  - Assumptions: NQ about 25,000 pts, commission about $5 per round trip (to check with a broker).
  - NQ taker round trip about 0.2 bp (1 tick about 0.1 bp + commission about 0.1 bp).
  - BTC perp taker round trip about 11 bp.
  - Even after correcting for the higher volatility of BTC (2 to 3 times), NQ is 15 to 25 times better in cost / typical move.
- **The Bybit book is not a real event stream**: deltas aggregated every 100 ms (200 levels since 2025-08-21). The order of events inside the window is lost. CME MBO keeps each order and its sequence.
- **Prototype month: February 2025.** NFP on 02-07 and CPI on 02-12 at 8:30 ET (checked on the BLS calendar). Holiday on 02-17. No NQ roll in the month. Short month, so cheaper. Outside the final test window.

### Budget
- Databento credits: $125 at sign-up, valid 6 months (checked in the official docs). Card required for verification.
- Personal budget: $100 maximum, kept in reserve at the start.
- Reference from the Databento portal: $125 is about 14 months of MBO for a single product (ES). NQ to be priced with `metadata.get_cost`.
- Timing rule: sign up only when the parser is ready; download all planned history before the credits expire.

### Phase 0: environment
- Repo skeleton created: tree, `pyproject.toml` (Python 3.12, uv), `.gitignore`, `.env.example`, YAML configs, check script, tests.
- **To do on the Mac:** `uv sync`, `scripts/check_environment.py`, `pytest`.
- **Done when:** pytest is green and a PyTorch computation runs on `mps`. Not validated yet.

## 2026-12-22: Prompt v2 and phase 1 preparation

### Decisions
- `CLAUDE.md` rewritten (v2): NQ L3 as target, ES and BTC as inputs, budget and MBO pitfalls.
- **Prototype reduced to 1 week**: NQH5, `mbo` + `definition`, from 2025-02-02 23:00 UTC to 2025-02-07 22:00 UTC (full session week, NFP on 02-07, no roll).
- Checked in the Databento docs (2026-12-22): MBO actions A/C/M/R/T/F/N; side of a trade = aggressor; prices as integers × 1e-9; synthetic snapshot at 00:00 UTC (Monday to Friday only, see the correction below); `ts_recv` vs `ts_event`.
- All repo files are in English. Chat stays in French.

### Delivered
- `configs/downloads/nq_prototype_week.yaml`, `src/ingestion/databento_download.py`, `scripts/download_databento.py` (free estimate, "yes" confirmation, resumable download, sha256, MANIFEST).
- Tests: 5 green, 1 skipped (MPS, to run on the Mac).
- Repo files copied to the Mac (`~/Desktop/Coding/Personal/Quant/event-lob-ml`). Committed and pushed (`dd41473`).

### Phase 0 validated (2026-12-22, on the Mac)
- Python 3.12.16, torch 2.16.0, lightgbm 4.7.0, databento 0.93.0 (uv 0.14.0, libomp installed with Homebrew).
- `scripts/check_environment.py`: environment OK, MPS computation OK.
- `pytest`: 6 passed.

### Corrections before the first download (2026-12-22)
- **Sunday book state**: Databento makes no daily snapshot on Sunday. The initial state comes from the weekly CME snapshot, before the session. The download now starts at 2025-02-02 00:00 UTC instead of 23:00 UTC. To check on the data: the snapshot is really there.
- **Batch instead of streaming**: streaming is billed per byte sent, so a restart is paid again. A batch job is billed once and can be downloaded again for 30 days. The job id is saved next to the data file.
- `.env.example` removed. The key goes only in `.env`.

### Decision: NQ and ES are both targets (2026-12-22)
- One shared transformer on the merged stream (sorted by `ts_recv`), one head per market.
- Reason: this is research. The joint model gives real questions (joint vs separate, direction of the influence, stability over time).
- Order: validate the NQ book first, then reuse the same code for ES. Backtest last, as an economic measure.
- Budget consequence: ES also needs MBO, so less history per market.

### Phase 1: NQ prototype week downloaded (2026-12-22)
- NQH5 `definition` (345 bytes) and `mbo` (1.42 GB on disk, 4.43 GB uncompressed). Estimated cost $7.43. Real cost: to read on the Billing page.
- Checks on the full `mbo` file: 79,104,909 records (same as the estimate), one instrument, `ts_recv` never goes back, `sequence` never goes back (outside snapshots), file complete until 2025-02-07 21:59:59 UTC.
- **Sunday snapshot confirmed**: 702 orders at 2025-02-02 13:51:53 UTC (flag `F_SNAPSHOT`). A download from 23:00 UTC would have missed it. Then one snapshot at 00:00 UTC each day, Monday to Friday (2,090 to 2,598 orders).
- First trade: 2025-02-02 23:00:00.17 UTC at 21,200. Price range of the week: 20,943 to 21,968.
- Trades (`T`): 1,935,729 records, 2,733,119 contracts. Only about 2.4% of the messages are trades.
- Price extrapolation from this single week: about $32 per month, $386 for 12 months. $125 is about 17 weeks, $225 about 30 weeks.
- **Still to do for phase 1:** real cost from the Billing page. `mbp-10` is now optional (phase 3).

### Correction: NQ cost in points (2026-12-22)
- `CLAUDE.md` said 1.25 pt for a taker round trip. Wrong: $10 / $20 per point = **0.5 pt** (2 ticks). The 0.2 bp figure was already right.

### Decision: prediction and decision logic (2026-12-22)
- One transformer for all event types. Head 1 = next event (pre-training). Head 2 = which barrier is touched first (fine-tuning).
- Horizons: 10 s, 1, 5, 15 min. Barriers scale with horizon and past volatility. Details and measured moves in `CLAUDE.md`, section 1.
- Phase 2 writes one Parquet file per CME session. Phase 3 is validated first with the free 00:00 UTC snapshots.

### Phase 2: NQ normalization (2026-12-22)

**Delivered**
- `src/calendars/cme_sessions.py`, `src/normalization/` (schema, conversion, quality counters, report), `scripts/normalize_databento.py`, `configs/normalization/nq_prototype_week.yaml`.
- Tests: 29 green, 1 skipped (MPS) in the Linux check. On the Mac: 30 passed.

**Results on the full week** (Linux check, then run on the Mac with the same counts)
- 79,104,909 messages in, 79,104,909 rows out. Read back and compared with the raw file: every column is identical, in the same order.
- 5 files, 0.93 GB in total (raw: 1.42 GB compressed). About 30 seconds.
- All prices are on a tick. 0 duplicates, 0 sizes of 0, sequence never goes back.
- Messages per session: 21.7 M, 14.4 M, 13.0 M, 12.3 M, 17.8 M (Monday to Friday).

**Fill volume (F) vs trade volume (T): solved, to the contract**
- F - T = 2,756,250 - 2,733,119 = 23,131 contracts.
- 22,202: the aggressor was already in the book (order modified to cross), so it gets its own fill.
- 929: auctions (10 trades with side N). Both sides get a fill.
- 22,202 + 929 = 23,131. Nothing is left. Volume statistics must use T only.

**Decisions**
- Files are cut at 17:30 ET, not at 17:00 or 18:00. Reason: 864 to 1,280 day orders are cancelled at 17:00:00.2 ET (old session), and new orders arrive from 17:45 ET (next session).
- The Sunday 13:51 UTC snapshot goes at the start of the Monday file: the weekend belongs to Monday.
- Schema completed: action N, `event_index`, `is_snapshot`, and the raw `flags`.
- **F does not change the book.** `CLAUDE.md` was wrong and is corrected. Databento docs say it, and a quick test agrees: with A, C, M and R only, the rebuilt orders are equal to the 5 daily snapshots (side, price, size), with 0 unknown orders over the week. When F is applied too, more than 30,000 errors appear in the first million messages.
- This quick test is not phase 3: queue order, price levels and crossed books are not checked yet.

**Seen in the data**
- 10 auctions: 5 session opens, 3 more in the first minute of Sunday, and 2 inside a session (Thursday 16:01:05 ET, Friday 10:00:05 ET). Probably short CME pauses, to confirm. The book can be crossed during a pause.
- The Friday file has no cancels after the close: the download stops at 17:00 ET.

**Still to do for phase 2**
- Compare the volume with the official CME volume of the week.

### ES normalized too, and merge check (2026-12-22)
- Decision: ES is prepared now, not after phase 3. Reason: the data is already on the disk, and the goal is one merged NQ + ES stream. Config: `configs/normalization/es_prototype_week.yaml`. The code did not change.
- Linux check on the full week: 62,059,751 messages, 5 sessions OK, 0.53 GB, about 23 seconds. Then run on the Mac with the same counts.
- Same quick book test as NQ: the rebuilt orders are equal to the 5 daily snapshots, with 0 unknown orders.
- Merge check on Thursday 02-06, 9:30 to 11:30 ET (4.39 M NQ + 2.99 M ES messages): no `ts_recv` is shared between the two markets, so the merged order has no ties in this window. `sequence` is not comparable (channel 8 for NQ, channel 0 for ES).
- 20,521 times in this window, the stream changes market in the middle of an event: keep one book per market.
- In this window, 2,048 messages last 1.8 s in the merged stream (median), against 3.0 s for NQ alone. The merged context is shorter in time: to remember in phase 8.
- The merge itself is not written yet. It comes after phase 3 (books).

### Phase 2 run on the Mac (2026-12-22)
- `pytest`: 30 passed. NQ: 79,104,909 messages in 34 seconds. ES: 62,059,751 messages in 26 seconds. All 10 sessions OK.
- Reports: `reports/phase2_quality_NQH5.md` and `reports/phase2_quality_ESH5.md`.
- Next: phase 3, one L3 book per market.

### Open problems
- **ES `mbo` is already on the disk** (0.95 GB, MANIFEST line of 2026-12-22 12:45 UTC, estimated $5.83), although the plan was to buy it after phase 3. Origin and real cost to confirm on the Billing page. Size: 3.475 GB uncompressed, 62,059,751 messages. NQ + ES = $13.26 per week: about 9 weeks with $125, 17 weeks with $225. One week per month over 12 months is about $159.
- Full period: spaced weeks or continuous history (phase 4).
- Real NQ / MNQ fees at a broker, for the cost model.

## 2026-12-22: Phase 3, L3 book of NQ and ES

### Rules checked in the official docs
- CME: new price or larger size = the order loses its place. Smaller size = it keeps it. The visible part of an iceberg goes to the back after each reload. Matching is FIFO.
- CME self-match prevention: by default the resting order is cancelled, and the matching continues.
- Databento: the daily snapshots keep the FIFO order. The CME priority number is not in the data.

### Delivered
- `src/book/` (book, events, volumes and OFI, checks, replay, output files, report), `scripts/build_book.py`, `scripts/plot_book.py`, `configs/book/`.
- 20 new tests. Linux check: 49 passed, 1 skipped (MPS). **To run on the Mac.**
- Reports: `reports/phase3_book_NQH5.md`, `reports/phase3_book_ESH5.md`. Figure: `reports/figures/phase3_nq_nfp_book.png`.
- Speed in Python: 2 min 43 s for NQ, 2 min for ES (checks and report). C++ is not needed at this stage.

### Results (Linux check on the full week, same code for both markets)
- **10 snapshots out of 10 are equal**, order by order, in queue order.
- 0 unknown order, 0 negative size, 0 trade at a price better than the best price.
- Depth change = added - cancelled - executed, to the contract, for each session.
- Crossed book: only before the open and during 5 pauses of NQ (3 in the first minute of Sunday, Thursday 16:01:00, Friday 10:00:00 ET). Each pause ends with an auction, with no normal trade inside. No pause for ES.
- OFI check, 10 s windows, 9:30 to 16:00 ET: R2 with the mid move of the SAME window = 0.52 to 0.75 (NQ), 0.65 to 0.81 (ES). With the NEXT window: at most 0.003. So the OFI is well computed, and alone, in a linear model, it predicts almost nothing at 10 s.

### Mistake found and corrected: iceberg reloads
- The first version compared the new size of an `M` with the size in the book. An iceberg reload with the same size kept its place. Wrong.
- The snapshots were equal with both versions. Only the FIFO test on the fills saw the problem.
- FIFO errors over the week: NQ 742 before, 36 after. ES 9,124 before, 189 after.
- The 225 errors left all come after 2 icebergs reloaded in the same event at the same price. The data does not give their new order. Out of 3.8 million tests: about 6 per 100,000. Known limit, not hidden: it has its own line in the report.

### Result that changes the cost model: the NQ spread is 2 to 3 ticks, not 1
- Time-weighted, 9:30 to 16:00 ET, by day: NQ median 2 or 3 ticks, mean 2.1 to 3.1. 1 tick only 1 to 6% of the time. ES: 1 tick 95 to 99% of the time.
- So a NQ taker round trip is about 0.75 to 1 pt, not 0.5 pt. `CLAUDE.md` is corrected (costs and break-even table).
- NQ stays better than BTC perp in cost / typical move (about 8 to 15 times, not 15 to 25). The market choice does not change.
- ES at $17.50 per round trip is now about the same cost in dollars as NQ.
- Limit: one single week, and a volatile one.
- NFP: the NQ spread is already about 25 ticks at 8:30:00 and reaches 147 ticks (36.75 pt) about 4.5 s later. A taker backtest at 8:30 with a constant spread would be false.

### Mistake found and corrected: the Sunday snapshot was read as a market event
- The first message of the weekly CME snapshot (the `R`) has no `F_SNAPSHOT` flag. The code looked at the first message of the event, so it missed this snapshot. It now looks at the last one. 1 new test.
- Effect, Monday files only: 702 (NQ) and 7,483 (ES) false rows in `queue_position`, 1 false row in each `book_state`, and 1 event too many in the reports. The book, the checks, the OFI and the spread were right.
- Found by comparing the number of rows with the number of real A, C, M and F messages. The queue files of the other days are exact.
- The files were written again with `--write-states` and checked (2026-12-22). Rows on Monday, as expected: `queue_position` 20,941,535 (NQ) and 16,955,350 (ES), `book_state` 16,919,872 (NQ) and 11,883,378 (ES).

### Files of book states (format approved by Alexandre on 2026-12-22)
- Command: `build_book.py ... --write-states`. Written on the Mac on 2026-12-22 and checked: 5 files per folder, no `.partial` file. Rows for the week: `book_state` 61,181,585 (NQ) and 44,748,644 (ES), `queue_position` 76,375,724 (NQ) and 59,325,989 (ES).
- `book_state`: one row per event that changes the 10 visible levels (61 M rows for NQ, 45 M for ES). `queue_position`: one row per message A, C, M, F.
- Measured size for the week: NQ 1.13 GB, ES 0.62 GB. Checked: the 10 levels in the files are equal to the 10 snapshots.

### Open problems
- The old Databento key is deleted (confirmed by Alexandre on 2026-12-22).
- Reason of the 5 NQ pauses: probably CME price limits on fast moves. Not confirmed (the `status` schema would tell).

### Phase 3 run on the Mac, and phase 1 closed (2026-12-22)
- `pytest`: 50 passed, then 51 with the test of the Sunday snapshot fix. NQ: 154 seconds. ES: 117 seconds. All 10 sessions without problems, same event counts as the Linux check. Same figure numbers.
- Real cost confirmed by Alexandre on the Billing page: same as the estimates, $7.43 (NQ) and $5.83 (ES), so $13.26. **Phase 1 is done.**
- The ES download was started by Alexandre. This closes the open problem above.
- NQ and ES use the same code but have separate files and separate books. **The merged NQ + ES stream is not written yet.** It is the next step.
- The format of the book state files is approved. The 20 files are written and checked. **Phase 3 is done** (commit `d56f908`).

## 2026-12-22: Merged NQ + ES stream

### Decisions (approved by Alexandre)
- One file per session with all the real messages of both markets, and two pointers to the book states. The 10 levels are not copied: it would be about 68 GB before compression.
- Same `ts_recv`: NQ first. A state of the other market must be strictly older, so this choice gives no information.
- New column `new_distance_ticks`: where a modified order goes. `distance_ticks` only says where it was. The price changes in about 99% of the `M` of NQ and 87 to 92% of the `M` of ES, so both distances are kept.
- Orders far from the price are kept. On Thursday, 24% of the A, C and M messages of NQ (9% for ES) are more than 10 ticks behind the best price. To test later: a model without the orders at more than 50 ticks.

### Delivered
- `src/events/` (schema, market stream, merge, file, checks, report), `scripts/merge_streams.py`, `configs/events/nq_es_prototype_week.yaml`, `tests/test_stream_merge.py` (11 new tests).
- Report: `reports/merge_NQH5_ESH5.md`.

### Results (Linux check on the full week, then run on the Mac with the same counts)
- 141,098,982 rows = 79,092,251 (NQ) + 62,006,731 (ES). 65,678 snapshot rows removed, with the `R` of Sunday.
- 2.13 GB, 59 seconds, checks included. C++ is not needed.
- Checks on every row: 0 pointer to the future, 0 pointer too old, 0 missing row, `ts_recv` never goes back. For every new order, the pointed book gives the same distance as phase 3.
- Second check with separate code that does not use `src/`: every message and queue column is equal to the source files on the whole week. A plain row by row replay of 3 parts per session (8.1 million pointers) finds 0 error.
- 5 instants are shared by NQ and ES in the week. 418,225 times, the market changes inside an event.
- 135 rows have no NQ state yet and 97 have no ES state yet (start of the sessions).
- Tests: 61 passed, 1 skipped (MPS) in the Linux check. On the Mac: 62 passed, merge in 42 seconds, 2.14 GB, 0 problem. **The merge is done.**

### Warning for phase 4: the clocks
- Thursday 02-06: the delay between `ts_event` and `ts_recv` has a median of 0.11 ms for both markets, but 1% of the messages are above 2.9 ms (NQ) and 1.4 ms (ES).
- When the stream changes market, `ts_event` gives the opposite order in 23% of the cases (median difference 0.09 ms, 1% above 3.6 ms). So a lead-lag below a few ms can be an effect of the clocks. Use both clocks.

### Open problems
- Databento says that the Sunday snapshots have no `F_SNAPSHOT` flag and a wrong queue order since 2025-12-07. It matters for the choice of the weeks to buy (phase 4).
- Still open from phase 2: compare the volume with the official CME volume.

## 2026-12-22: Phase 4, parts 1 to 3 (description, moves and costs, activity)

### Decisions (approved by Alexandre)
- Order of phase 4: description, moves and costs, activity, then orders and sweeps, then lead-lag. The easy statistics come first because they show anomalies before the most fragile measure.
- Five windows (New York): 18:00-03:00, 03:00-08:30, 08:30-10:30, 10:30-16:00, 16:00-17:00.

### Delivered
- `src/eda/`, `scripts/run_eda.py`, `configs/eda/nq_es_prototype_week.yaml`, `tests/test_eda.py` (18 new tests).
- Report: `reports/phase4_eda.md`. Figures: `phase4_moves_costs.png` and `phase4_activity.png`.
- Linux check on the full week: 79 passed, 1 skipped (MPS). 19 seconds, 1.9 GB of memory. C++ is not needed. Then run on the Mac: same report as the Linux check (commit `798a631`).
- Second check with separate code (DuckDB, without `src/`) on 08:30-10:30, both markets, 5 sessions: same action shares, mean spread, depth of the best level, 5 min moves, costs and break-even.

### Results (one single week, and a volatile one)
- **Cost against move.** Break-even = share of right directions needed if every window is traded. It supposes that being right does not depend on the size of the move.

| Horizon | NQ 08:30-10:30 | NQ 10:30-16:00 | ES 08:30-10:30 | ES 10:30-16:00 |
|---|---|---|---|---|
| 10 s | 66.2% | 66.4% | 79.2% | 82.0% |
| 1 min | 56.6% | 56.9% | 61.8% | 63.1% |
| 5 min | 53.1% | 53.1% | 55.3% | 56.0% |
| 15 min | 52.2% | 52.0% | 53.5% | 53.8% |

- NQ needs a lower hit rate than ES at every horizon. The ES tick is large compared with its moves.
- At night (18:00-03:00), NQ needs 70% at 1 min and ES 81%. 10 s is out of reach for a taker at night.
- These rates say what is needed, not what is possible. Nothing here shows that the direction can be predicted.
- 60 min: only 10 windows in 08:30-10:30 for the whole week. Not reliable.
- **Sizes**: 96.9% of the new NQ orders are for 1 contract (ES 79.7%). The size of an NQ order carries little information. The best NQ level has 2.0 contracts on average, against 18.0 for ES.
- **Context of the model**: 2,048 merged messages last 1.2 s (median) in 08:30-10:30 and 2.2 s in 10:30-16:00, but 21 s at night. So a horizon of 5 min is about 250 contexts long at the open. This is a real risk for the central hypothesis, to handle in phase 8.
- **Returns**: very fat tails (excess kurtosis at 1 min: 34 for NQ, 44 for ES). Autocorrelation of the returns between 0.00 and -0.04 up to 1 min. It is about -0.10 at 5 min for both markets, but with 1,375 returns, very fat tails and two markets that move together, this is not proven. The size of the moves has a memory (0.31 to 0.37): the magnitude is easier to predict than the direction.
- **NQ and ES in the same window** (not a prediction): correlation 0.88 at 1 s and 0.93 at 10 s.
- **Activity**: the window 08:30-10:30 mixes two regimes. The messages jump by about 10 times at 9:30. The most volatile minute is 10:00.

### Lead-lag: rules fixed before any result on real data
- Tool: Hayashi-Yoshida correlation, on the real times of the mid price changes, no time bars.
- **Main measure: position of the peak, with NQ put on a price grid as coarse as the ES one.** Raw prices and the ratio of the two sides (LLR) are only extra information.
- Lags, both directions: 0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500 ms, 1, 2, 5, 10, 30, 60 s. 37 lags x 5 windows x 5 sessions x 2 clocks = 1,850 numbers per version.
- A market leads only if: same direction on the 5 sessions and with both clocks, confidence interval (blocks of time) that excludes 0, and a peak larger than the clock error. **Below 5 ms: "cannot be decided".**
- 5 sessions out of 5 is weak alone: 6% by pure chance (2 x 1/32). The two clocks are not independent proofs.
- Controls: a known delay added to real data, and a false pair (ES shifted by 10 min) that must give about 0.
- Prediction is measured apart: does the past of NQ help to predict ES beyond the past of ES, and the opposite? Fitted on past sessions, tested on the next one.
- Why the same grid: one ES tick is about 3.5 times larger than one NQ tick in relative terms. Test on fake data, no real delay: with raw prices the peak is at -2 ms and the ratio (0.68) says that ES leads. With bars of 100 ms, NQ seems to predict ES (correlation 0.16). Both are false. With the same grid, delays of 0, +20 and -20 ms are found (step of the test: 2 ms). The simulation is simple: it proves that the trap exists, not its size on real data.
- Mid price changes on Thursday: 1.70 M for NQ, 0.20 M for ES.

### Open problems
- Should 08:30-10:30 be split at 9:30? **Solved on 2026-12-22: yes** (see part 4).
- `CLAUDE.md` still mentions BTC as an input in several places, but its phase 7 does not any more (edit by Alexandre, 2026-12-22). **Solved on 2026-12-22: BTC is removed** (see part 4).

## 2026-12-22: How far back the model looks (decision for phase 8)

### Problem
- 2048 merged messages last 1.2 s (median) in 08:30-10:30, 2.2 s in 10:30-16:00, 14 s in 03:00-08:30 and 21 s at night. The number 2048 is a usual starting point, not a result.
- 5 min at the open is about 524,000 messages, 256 times more. Full attention would compare about 65,000 times more pairs, and the prototype week has only about 270 such sequences without overlap.

### Decision (approved by Alexandre)
- **Recent past in detail + old past in summary**: the last 2048 messages, plus about 250 older blocks of 2048 messages, one learned vector per block. About 2300 elements to read, and about 5 min of past at the open.
- Limits: a summary loses information, it needs two trainings, and the old past may contain no useful signal.
- Research question: how far back is it useful to look, for each horizon? Three models on the same test: 2048 messages, 8192 messages, 2048 messages + 250 summaries. A negative result is a result.
- First filter in phase 6, much cheaper: LightGBM with and without the slow past.
- **Sizes to test, fixed in advance (approved by Alexandre).** Start: 2048 + 250. Then, in this order:
  1. 2048 + 500: does a longer past help? About 10 min at the open, attention cost about 1.2 times the start.
  2. 4096 + 250: does more detail help? About 2.4 s of detail at the open, attention cost about 3.6 times.
  3. 4096 + 500: only if the first two help. Attention cost about 4 times.
- One change at a time, to know what helps. The choice is made on the validation data, never on the test. Every try goes in the journal.
- The costs are computed from the number of elements squared, not measured. The small model must also compute twice as many summaries with 500 blocks.
- Training on the whole session, results given for each part of the day.

### Extensions (not planned now)
- Local attention: each layer looks at a near block, and the layers add up. About 5 to 20 s at the open (estimate).
- Model with a memory (Mamba type): long past in theory, but compressed. Support on the Mac to check.
- Removing the orders very far from the price: small gain alone. It joins the test already planned without the orders at more than 50 ticks.
- Nothing is measured on the Mac yet: the real speed will decide the sizes.

## 2026-12-22: Phase 4, part 4 (orders and sweeps)

### Decisions (approved by Alexandre)
- **08:30-10:30 is split at 9:30**, before any lead-lag result. Six parts of the day. The main window of the report is 09:30-10:30. The rules of the lead-lag do not change, but there are now 37 lags x 6 windows x 5 sessions x 2 clocks = 2,220 numbers per version instead of 1,850.
- The parts of the day only present the statistics. The model is trained on the whole session.
- **BTC is removed from the project**, as a target and as an input. One line stays in the rejected sources of `CLAUDE.md`.
- **Two durations.** Life = from the A to the C of an order. Stay = time at one price: an M that changes the price ends it, an M that changes only the size does not. Clock: `ts_event`.
- Lives without a known start or end are counted apart. The day orders cancelled by CME after 17:00 too: this is not a decision.
- **Correction of the rule for the grouped trades**: same event and same `order_id` (on a T, it is the one of the aggressor). The old rule (time and side) mixed several orders in 3% of the NQ events with a trade and 1.2% of the ES ones (measured on Thursday).

### Delivered
- `src/eda/`: `order_rows.py`, `order_life.py`, `order_stats.py`, `order_report.py`, `sweep_stats.py`, `sweep_report.py`, `report_text.py` (helpers moved out of `eda_report.py`). `tests/test_order_stats.py` (13 new tests).
- Same script and same report, sections 4 and 5. New figure: `phase4_time_at_price.png`.
- Linux check on the full week: 92 passed, 1 skipped (MPS). 47 seconds, 3.1 GB of memory. C++ is not needed. **To run on the Mac.**
- Second check with separate code (DuckDB, without `src/`, moves found from the price, events found from `ts_event`), both markets, 5 sessions: same counts of lives, stays and incomplete orders, same shares. The medians agree within the width of a histogram bin (about 2.3%). The only difference: 14 (NQ) and 18 (ES) aggressive orders are "first" in one code and "follower" in the other, because two events can share the same `ts_event`. The totals are equal.
- Volume: first orders + followers + auctions = 2,733,119 NQ contracts, the T volume of phase 2.

### Results (one single week, and a volatile one)

| Whole week | NQ | ES |
|---|---|---|
| Orders with a complete life | 30,296,357 | 23,737,630 |
| Cancelled / filled | 91.9% / 8.1% | 77.9% / 22.1% |
| Median life of a cancelled order | 58 ms | 150 ms |
| Median time at one price | 72 ms | 254 ms |
| Median time at the best price, 09:30-10:30 | 10 ms | 33 ms |
| Sweeps, share of the aggressive orders | 6.5% | 1.0% |
| Sweeps, share of the contracts | 22.5% | 8.9% |
| Median size of a sweep | 4 | 15 |

- **Incomplete lives are rare**: 1,973 orders already there and 2,981 still alive for NQ, 26,090 and 26,665 for ES. They matter only far from the price.
- **The distance changes the behaviour.** For NQ, 15% of the orders that improve the best price are filled, 8% at the best price, 4% one tick behind. For ES: 68%, 25%, 13%. Above 50 ticks, 82% (NQ) and 73% (ES) of the stays end with a move: these orders follow the price.
- **A few orders make most of the M.** Orders modified more than 20 times: 0.4% of the NQ orders and 38% of the M, 0.2% of the ES orders and 64% of the M.
- **Followers**: 75,285 (NQ) and 77,275 (ES) aggressive orders come after another one in the same event. More than 99% have an older `order_id` than the first order, and only 1 (NQ) and 4 (ES) were visible in the book before. It looks like stop orders. It is not proven.

### For the tokenizer (phase 7), ideas to test
- The distance groups better / 0 / 1 / 2 to 5 / 6 to 10 / 11 to 50 / more than 50 separate different behaviours. The final bounds are fitted on the training set only.
- The time since the last message of the same order, and "moved or not", carry information that an `M` alone does not show.
- The T messages of one aggressive order are one decision. Its number of levels can be one field.
- These are descriptions. Nothing here shows that the price can be predicted.
