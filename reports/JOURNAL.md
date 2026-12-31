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
- Linux check on the full week: 92 passed, 1 skipped (MPS). 47 seconds, 3.1 GB of memory. C++ is not needed. Then run on the Mac: 93 passed, 32 seconds, same report as the Linux check (commit `f5ab601`).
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

## 2026-12-22: No lead-lag measure in phase 4

### Decision (approved by Alexandre)
- **The lead-lag is dropped before any result on real data.** The rules written above (parts 1 to 3) are not used.
- Reasons: it is not an input of the model, which must learn the links between NQ and ES alone, from the messages. The horizons go from 10 s to 15 min, so a few ms matter little. Below 5 ms the clocks cannot decide anyway.
- **The useful question moves to phase 6**: does the past of one market help to predict the other, beyond its own past? LightGBM with and without the features of the other market, at each horizon, same test set.
- The final test stays in phase 9: one joint model against two separate models.
- If a strange result appears later at a very short horizon, the rules above can be used again.

### Left in phase 4
- Conclusions of the phase, then the choice of the weeks to buy (dates, number, price). Nothing is bought without the approval of Alexandre.
- Before that: check the status of the Databento problem on the Sunday snapshots since 2025-12-07.

## 2026-12-22: Phase 4, conclusions

All the numbers come from `reports/phase4_eda.md`. One week, and a volatile one. No new market statistic was computed.

### Measured
- **Horizons, NQ.** Break-even hit rate at 09:30-10:30: 60.2% (10 s), 54.3% (1 min), 51.8% (5 min), 51.5% (15 min). At 10:30-16:00: 66.4%, 56.9%, 53.1%, 52.0%.
- **Horizons, ES.** Higher everywhere: 58.8% (1 min) and 53.4% (5 min) at 09:30-10:30, 63.1% and 56.0% at 10:30-16:00.
- **08:30-09:30 is not a good window by itself**: NQ needs 61.6% at 1 min and 58.3% at 5 min, more than 10:30-16:00. The week has one NFP, so the minutes after a macro number are not measured well.
- **The activity jumps at 9:30**: about 9 times more NQ messages than in 08:30-09:30, and 2.3 times more volatility.
- The size of the moves has a memory (autocorrelation 0.31 to 0.37). The direction has almost none up to 1 min.

### Priorities
1. Main horizons: **1 min and 5 min**. 15 min is kept, but it gives few independent windows (455 per week). 10 s is kept as a test of the signal, not as a trading horizon. 60 min is dropped.
2. Main moments to report: **09:30-10:30, then 10:30-16:00**. 8:30 is kept as an event (macro days), not as a daily window. Training still uses the whole session.

### What it changes
- **Labels (phase 5).** (a) A volatility computed on the past only is too low just after 9:30: correct it with the usual profile of the day, fitted on the training set. (b) Use the real spread at the entry. (c) ES moves 1 to 2 ticks at 10 s: no trading label for ES at 10 s. (d) Add a label for the size of the move, next to the direction.
- **Features (phase 6).** Spread, time of day, past volatility and OFI on several windows (1 s to 30 min), other market. OFI alone, in a linear model, explains at most 0.3% of the next 10 s: do not expect much from it alone. To test: counts of orders instead of sizes for NQ (96.9% of the new orders are for 1 contract).
- **Tokenizer (phase 7).** Size buckets per market. The 7 groups of distance as a start. Time since the last message of the same order. One aggressive order = one decision, with its number of levels. 2048 messages last 1.1 s at 09:30-10:30: the summary of the old past is needed to even see 1 min.

### Assumed, not measured
- Commission of $5 per round trip. Execution at the quoted price, with no latency and no slippage.
- Break-even supposes that being right does not depend on the size of the move.
- The followers are stop orders.

### What one volatile week cannot say
- If the spread of NQ is 2 to 3 ticks in a calm market. If the order of the horizons stays the same: calm weeks have smaller moves, so higher break-even rates are possible.
- The effect of CPI, FOMC, rolls and holidays. The stability from month to month, which is the subject of phase 10.
- **If anything can be predicted.** Phase 4 says what is needed, not what is possible.

### How many windows a test needs (computed, not measured)
- Standard error of a hit rate near 50% = 50% / square root of the number of trades, if the trades are independent. This is optimistic.
- 3 test weeks, 5 min, 09:30-10:30: 180 windows, 3.7 points. 09:30-16:00: 1,170 windows, 1.5 points. 1 min, 09:30-16:00: 5,850 windows, 0.65 points. The top 5% of these: 292 trades, 2.9 points.
- So 5 min at the open alone cannot be proven with a few weeks. The main test must use 1 min and 5 min on 09:30-16:00.

### Databento, checked again on 2026-12-22
- **Sunday snapshots: still "fix in progress"**, no date given. All the weeks since 2025-12-07 are concerned. The Monday 00:00 UTC snapshot is right, so the book can start from it. This loses 1 hour of Sunday evening in winter and 2 in summer. Our code does not do it yet.
- 2026-07-30: data degraded on all channels, issue closed after a planned regeneration. To confirm with `metadata.get_dataset_condition` (free) before buying this week.
- Credits: $125, 6 months. A batch job is paid once and can be downloaded again for 30 days.
- Price found from our two files: $1.80 per GiB of uncompressed MBO. The price of a week depends only on its number of messages. A more active week than the prototype costs more.

### Open
- Choice of the weeks: decided just below. Nothing is bought.

## 2026-12-22: Weeks to buy (plan B) and role of the 10 s horizon

### Decision (approved by Alexandre)
- **Plan B: 13 new weeks, one every 7 weeks.** Not bought now: the pipeline is finished on the prototype week first. The credits expire about June 2027, so the purchase must be done before.
- Rule, fixed before any price was seen: start at 2025-02-02, step of 7 weeks. A week with a US holiday or a degraded day is replaced by the next one. New contract from the Monday before the third Friday of the expiry month.
- Weeks, by their Sunday:
  - Training: 2025-02-02 (prototype), 2025-03-23, 2025-05-11, 2025-07-06, 2025-08-17, 2025-10-05, 2025-11-30, 2026-01-11, 2026-03-01.
  - Validation: 2026-04-19, 2026-06-07.
  - Final test, never looked at before phase 11: 2026-07-26, 2026-09-13, 2026-11-01.
- If it is too expensive, remove training weeks in this order: 2025-05-11, 2025-10-05, 2026-01-11. Never "the most expensive one": it would remove the volatile weeks.
- Estimate at the price of the prototype: $172, so about $61 above the credits. The exact price (`get_cost`) must be approved before any download.

### 10 s for NQ (question of Alexandre)
- The conclusions above said that 10 s is not a trading horizon. Too strong for NQ at 09:30-10:30: the break-even is 60.2%. **NQ at 10 s, 09:30-10:30, stays a candidate.** Outside this hour the bar is 66% or more.
- A hit rate of 70% on every window needs an R2 of about 35%. On the top 5% of confidence, about 5% is enough. OFI alone gives at most 0.3%. These numbers suppose normal returns: orders of magnitude only.
- So 70% can only be a goal on a small selection of trades. It is not a result, and not a target to tune for: the measure stays the gain after costs.
- At 10 s, latency and slippage matter much more than at 1 min. Not in the numbers above.

### Two additions (approved by Alexandre)
- **Horizon of 30 s added, for NQ only.** Break-even at 09:30-10:30: about 56%. This is an estimate from the 10 s and 1 min moves, to measure in phase 5. The horizons are now 10 s, 30 s, 1, 5 and 15 min.
- **Ambition: 70% of winning trades on the top 5% of confidence, NQ at 10 s, 09:30-10:30.** With the mean move and cost of the prototype week, this is about +3.6 ticks ($18) per trade, before latency and slippage. It supposes that the hit rate does not depend on the size of the move.
- It is a goal, not a forecast. The model is not tuned or stopped on this number. The choice is made on the gain after costs, on validation data.
- The top 5% is about 18 windows of 10 s per day in this hour, so about 270 in the 3 test weeks: error of about 3 points on the hit rate. The confidence threshold is fixed on validation data, never on the test.

## 2026-12-22: Phase 5, labels

### Method
- One decision per second. Label = first barrier touched by the mid price: up, down or neither. The real spreads at the entry and at the exit are kept in the file, the commission is not.
- Barrier = width x expected move. Expected move = volatility of the last 30 minutes (moves of 10 s), corrected with the usual shape of the day (one value per 15 minutes).
- The shape is fitted on Monday to Wednesday only. Thursday and Friday check it. The 30 minutes were compared with 5, 10, 60 and 120 minutes on Monday to Wednesday only: 10 and 30 minutes are the best, almost equal.
- Second label for the size of the move: realized volatility during the horizon.
- A label never crosses the close. `src/labels/splits.py` has the purging and the embargo, for phase 6.

### Delivered
- `src/labels/`, `scripts/build_labels.py`, `configs/labels/nq_es_prototype_week.yaml`, `tests/test_labels.py` (15 new tests). Report: `reports/phase5_labels.md`.
- Linux check on the full week: 107 passed, 1 skipped (MPS). 9 seconds, 1.9 GB of memory, 114 MB of files. C++ is not needed. Then run on the Mac (2026-12-23): 108 passed, about 6 seconds, same row counts as the Linux check.
- Second check with separate code (no `src/`, plain walk on the raw book states): 15,000 random labels, both markets, 5 sessions. Barrier, label, exit time, exit move and spreads: 0 difference.
- Anti-lookahead on the real data: all the prices of Friday after 10:00 were changed. 0 barrier and 0 finished label changed before 10:00.

### Results (one single week, and a volatile one)
- **The shape of the day is needed.** NQ, 09:30-09:35, new sessions: the real move is 2.88 times the expected one without it, 1.33 with it. Only 10 minutes of data, so not precise.
- **It fails at 8:30 on Friday (NFP)**: 1.70 with the shape, 1.38 without. The shape was fitted on 3 days without such a number. The macro calendar must be a feature in phase 6.
- **Width.** NQ, 09:30-10:30:

| Horizon | Neither, 0.5 | Neither, 0.75 | Neither, 1.0 | Break-even, 0.5 | Break-even, 0.75 | Break-even, 1.0 |
|---|---|---|---|---|---|---|
| 10 s | 5.9% | 25.5% | 46.5% | 65.7% | 62.3% | 61.2% |
| 30 s | 5.6% | 23.3% | 44.3% | 59.2% | 57.2% | 56.5% |
| 1 min | 4.7% | 22.0% | 42.9% | 56.5% | 55.1% | 54.6% |
| 5 min | 3.2% | 21.5% | 47.3% | 53.1% | 52.4% | 52.1% |

- **Width 0.75 is proposed**: about 38% up, 38% down, 24% neither. 0.5 costs too much. 1.0 gains about 1 point or less, but almost half of the labels say nothing. The files contain the 3 widths. To be confirmed by Alexandre.
- Up and down are balanced on the whole session. At 09:30-10:30, 5 and 15 min are not (NQ, 15 min: 48% up, 29% down): only 5 mornings, so this is the trend of the week, not a rule.
- **30 s measured for NQ** with the method of phase 4: break-even 55.7% at 09:30-10:30, 59.7% at 10:30-16:00. It confirms the estimate of 56%.
- The ambition of 70% at 10 s with the barrier of width 0.75: 0.4 x 15.7 - 3.9 = about +2.4 ticks per trade ($12), and not +3.6 as with the full move. Before latency and slippage.
- ES at 1 min, whole session, width 0.75: 48% of the barriers are smaller than 2 costs. ES at 1 min makes sense only in the day session.

### Limits
- 410,685 decisions at 1 min are only about 6,845 windows without overlap. Tests must use the second number.
- Latency is not included. It is part of the backtest (phase 11), but at 10 s it can remove the gain.

## 2026-12-23: Phase 6, rules fixed before any result

### Decisions (approved by Alexandre)
- **Barrier width: 0.75.** Chosen on the balance of the labels and the costs, not on the result of a model. The other widths are not tested in phase 6: keeping the best of 3 would be multiple testing.
- **Two rounds:**

| Round | Training | Validation | Test |
|---|---|---|---|
| 1 | 02-03, 02-04 | 02-05 | 02-06 |
| 2 | 02-03 to 02-05 | 02-06 | 02-07 (NFP) |

- **The shape of the day is fitted again in each round, on its own training days.** The current label files use 02-03 to 02-05: right for round 2, not for round 1 (02-05 is its validation day).
- **Four versions, same rows and same test:** (1) own market, last 2048 messages. (2) = 1 + slow past, 1 to 30 min. (3) = 1 + other market. (4) = both.
- **Main test:** NQ, 1 min, decisions from 09:30 to 16:00.
- **Second test:** NQ, 10 s, 09:30-10:30, top 5% of confidence (the ambition of 70%). The confidence threshold is fixed on the validation day.
- **Everything else is exploratory** (4 versions, 2 markets, 3 or 5 horizons = 32 models per round). No conclusion is drawn from it.
- **Main measure:** quality of the probabilities (log loss), against a naive model that always gives the label frequencies of the training days. The gain after costs comes second: too noisy on two days.
- Every try goes in the journal. A result that looks too good is first treated as a leak from the future.
- One week is a test of the pipeline, not a proof: 2 test days, one of them with an NFP.

## 2026-12-23: Phase 6, features and model settings, fixed before any result

### Decisions (approved by Alexandre)
- **NQ first, at 1 min and 10 s.** NQ is cheaper to trade than ES (break-even at 1 min, 10:30-16:00: 58.1% against 66.6%). ES is only a source of information for now. ES as a target and the other horizons come later. So 5 models x 2 horizons per round, not 32.
- **The 2048 messages are those of the market itself**, not of the merged stream. In the merged stream, the window of NQ would depend on the activity of ES, so version 1 would already know something about ES. The other market is read over the same time.
- **Rule changed: 10 s and 30 s are added to the slow past** (it was 1 to 30 min). Reason, measured on 02-04 and 02-05: 2048 NQ messages last 2.5 s (09:30-10:30) and 6.6 to 7.7 s (10:30-16:00), so nothing described the past between a few seconds and 1 min.
- **Version 0 added**: time, calendar, spread and barrier only. It shows what is possible without any order flow.
- These 5 base features are in all the versions. The barrier is one of them: it defines the question.
- Number of features: 5, 19, 43, 35 and 85 (versions 0 to 4). Version 4 = 2 + the fast and the slow past of the other market.
- Questions: 3 against 1, and 4 against 2 (does ES help?). 2 against 1 (does the slow past help?).
- Never used as a feature: price level, date, day of the week. With 2 or 3 training days, the model would learn the days by heart.
- **Calendar**: only NFP, CPI and FOMC count as major. Then the feature is constant on the training days of this week: it can have no effect. JOLTS (Tuesday 10:00) would only teach "Tuesday 10:00". Dates checked on the BLS site.
- **LightGBM**: 4 tries per model, the same for every version: 7 or 15 leaves, and at least 50 or 200 independent windows per leaf (at 1 min, 50 windows = 3,000 rows). Choice and early stopping on the log loss of the validation day.
- **Mirror**: each training row is copied with up and down exchanged, so the model cannot learn the trend of the week. Limit: a real difference between rises and falls is lost.
- **Overlapping trades**: one position at a time. The signals before the exit are ignored.
- Confidence = |P(up) - P(down)|. The limits of 1%, 2% and 5% are fixed on the validation day.
- Error intervals: blocks of 15 min, so 26 blocks per test day at 09:30-16:00. They will be wide.
- The log loss is cut in two parts: barrier touched or not, then up or down. Beating the naive model is not a proof that the direction is predicted.

## 2026-12-23: Phase 6, step 1, features of NQ

### Delivered
- `src/features/`, `src/calendars/macro_calendar.py`, `scripts/build_features.py`, `configs/features/`, `configs/calendars/macro_releases.yaml`, `tests/test_features.py` (14 new tests). Report: `reports/phase6_features.md`.
- Small additions to existing code: `sweep_stats.py` gives the event and the side of each aggressive order, `price_path.py` gives the highest and lowest price of a window.
- One file per session, one row per second. The moves are in basis points in the file. They are divided by the barrier later, because the barrier depends on the horizon and on the round. No model is trained, no label is used.
- Linux check on the full week: 121 passed, 1 skipped (MPS). 25 seconds, 2.4 GB of memory, about 105 MB of files. C++ is not needed. Then run on the Mac: 122 passed, about 15 seconds, same files.

### Checks
- **No look at the future, on the real files.** The merged file and the two `book_state` files were cut at one instant, then all the features were computed again. 3 cuts: Friday 10:00:00, Friday 08:30:02 (NFP), Thursday 14:37:11, also in the middle of a second. Every value before the cut is exactly the same, for all the columns. Control: a leak of 1 second added on purpose is seen.
- Second check with separate code (no `src/`): 600 random decisions, 5 sessions, 80 features, 48,000 values. Largest relative difference: 0.0000001 (rounding of the file).
- Mid price and spread are equal to those of the label files, for every decision at 10 s and 1 min.
- Mirror: the features of a market with up and down exchanged are the same features with the sign changed.

### Choices made while coding
- An aggressive order is known only at the end of its event. Before that, we cannot know if it has finished.
- A flow with no trade gives 0. A slow window longer than the age of the session gives an empty value: only in the first 30 minutes after 18:00.
- For the other market, the duration of the window is replaced by its number of messages: the duration would be the same number twice.

### Seen in the data
- **`gap_imbalance` is almost useless in the main test.** On 02-03 and 02-04, the first 5 levels of ES have no hole (at most 0.1% of the time), and those of NQ rarely at 10:30-16:00 (0.7% to 13%). At night, NQ has holes 41% to 69% of the time. The feature is kept: the list was fixed before.

## 2026-12-23: Phase 6, last settings, fixed before any result

The features were built again on the Mac: 122 tests passed, about 15 seconds, files equal to the Linux check. These settings are usual choices made by Claude, written before the first model. The settings of LightGBM are fixed now too, so the results of the logistic regression cannot change them.

- **Training**: the 5 versions are trained on the whole session, one row per second. The model is not trained again on the validation day before the test.
- **Purging**: nothing to remove. Each session is entirely in one group, a label never crosses the close, and no feature looks into the previous session.
- **Logistic regression**: 3 classes. 4 strengths of L2 penalty on the mean loss: 0.0001, 0.001, 0.01, 0.1. Features centered and scaled on the training rows, limited to 5 standard deviations, empty value = the mean. Time of day as sine and cosine, logarithm of the spreads and of the barrier: a straight line cannot use them well otherwise.
- **LightGBM**: learning rate 0.03, at most 1,000 trees, stop after 50 trees without progress, half of the features and half of the rows for each tree, seed 1. The mirror rows are not independent, so the smallest leaf is counted in original rows: 50 windows at 1 min = 3,000 rows, so 6,000 with the mirror.
- **Choice** of the penalty and of the tree settings: log loss on the whole validation session.
- **Skill** = (log loss of the naive model - log loss of the model) / log loss of the naive model. 0 = naive. It is cut in size (touched or not) and direction. The two parts add up exactly.
- **Trades**: the limit of confidence comes from the validation day, in the same part of the day as the test. A trade is won if its gain after costs is positive.
- **Error intervals**: 95%, 10,000 random draws of blocks of 15 min, the two test days together: 52 blocks for the main test. The second test has only 8 blocks: its interval is not reliable.

## 2026-12-23: Phase 6, step 2, logistic regression on NQ

### Delivered
- `src/training/` (`decision_rows.py`, `baseline_run.py`), `src/models/logistic.py`, `src/evaluation/`, `scripts/run_baseline.py`, `configs/models/nq_logistic.yaml`, `configs/labels/nq_round1.yaml`, `tests/test_baseline.py` (11 new tests). Report: `reports/phase6_logistic.md`.
- Labels of round 1 in `labels_round1`, with the shape of the day of 02-03 and 02-04 only. About 9% of the 1 min labels are different from those of round 2, so the new files were needed.
- Linux check: 132 passed, 1 skipped (MPS). 54 seconds, 2.1 GB of memory. Then run on the Mac: 133 passed, same settings chosen, same skill (0.01 point of difference at most). A few trades are different, see step 3.
- Tries: 4 penalties x 5 versions x 2 horizons x 2 rounds = 80 models. The settings were not changed after the result.

### Results (2 test days, 02-06 and 02-07)

| Skill against the naive model | Main test (1 min, 09:30-16:00) | Second test (10 s, 09:30-10:30) |
|---|---|---|
| Version 0 | 1.18% [0.42, 2.01] | 1.48% [0.45, 2.50] |
| Version 1 | 2.94% [1.82, 4.14] | 4.79% [2.12, 8.10] |
| Version 2 | 2.94% [1.63, 4.32] | 5.19% [2.37, 8.89] |
| Version 3 | 3.38% [2.09, 4.78] | 5.16% [3.04, 7.89] |
| Version 4 | 2.98% [1.60, 4.43] | 5.44% [2.75, 9.00] |

- **All the skill is in the size, not in the direction.** Direction part of the main test: between -0.12% and -0.55% for versions 1 to 4, so slightly worse than the naive model. AUC of the direction: 0.486 to 0.513.
- The order flow helps to predict if a barrier is touched: version 1 against 0 = +1.76% [0.94, 2.64]. The two strongest weights are the time of the last 2048 messages (a fast market) and the size of the barrier.
- Slow past (2 against 1): 0.00% [-0.37, 0.38]. No help seen in a linear model.
- **ES (3 against 1): +0.44% [0.10, 0.78], in the size only.** Not confirmed by 4 against 2: +0.03% [-0.33, 0.40]. Round 1: 0.20% [-0.26, 0.68], round 2: 0.67% [0.21, 1.16]. A hint, not a result.
- **No version earns money.** Main test: the mean gain after costs is negative in the 12 cases, between -3.0 and -6.7 ticks per trade. Before costs, it is between -2.9 and +0.6 ticks, for a cost of about 4 ticks.
- **The ambition of 70% is far.** Second test, top 5%: 47% to 50% of won trades. Best of the 12 cases: 56%, on 87 trades, and it still loses 4.0 ticks per trade.

### Checks
- Separate code (no `src/`): same skill for the 20 models. Same number of trades and same gains in 8 cases. A model fitted again with another program gives the same probabilities (mean difference 0.0002).
- Placebo: training labels moved by 2 hours. Version 1 against 0 falls from +1.76% to -0.33% (main test), and from +3.30% to +0.20% (second test). So the skill comes from the link between features and labels, and not from the pipeline.
- Mistake found in the first report: version 0 had trades, but nothing in it makes a difference between up and down, so P(up) - P(down) was only a rounding noise. The report now shows no trade for version 0. No other number changed.

### Limits
- A linear model cannot see a link such as "the flow matters only when the spread is small". LightGBM can.
- 2 test days, one with an NFP. The second test has 8 blocks: its intervals are not reliable.

## 2026-12-23: Phase 6, step 3, LightGBM on NQ, and conclusions

### Delivered
- `src/models/boosting.py`, `configs/models/nq_lightgbm.yaml`, 2 new tests. Reports: `reports/phase6_lightgbm.md`, and the summary `reports/phase6_baseline.md`.
- Linux check: 134 passed, 1 skipped (MPS). LightGBM: about 35 minutes on 2 cores. Then run on the Mac (2026-12-23): 135 passed, logistic about 3 minutes, LightGBM about 10 minutes. Same skill and same intervals as the Linux check for the two models, same trades for LightGBM. One row of trades differs in the logistic report (770 trades against 771). **Phase 6 is done for NQ.**
- Tries: 4 settings x 5 versions x 2 horizons x 2 rounds = 80 models, with the settings written before the first result.
- **Change after a result, in the logistic regression**: the solver is more precise (tolerance 1e-7 instead of 1e-4). Reason: the Mac and Linux gave the same skill but not exactly the same trades. It is not a setting of the model. The skill does not change (0.02 point at most), the gains per trade move by 0.8 tick at most, and all of them stay negative. It is slower: 9 minutes on 2 cores.
- scikit-learn 1.10 is now the minimum version: it renames the parameter `C` to `alpha`.

### Results, skill against the naive model

| Version | Logistic, 1 min | LightGBM, 1 min | Logistic, 10 s | LightGBM, 10 s |
|---|---|---|---|---|
| 0 | 1.18% | 1.27% | 1.48% | 3.21% |
| 1 | 2.94% | 2.57% | 4.78% | 4.39% |
| 2 | 2.94% | 2.33% | 5.19% | 4.96% |
| 3 | 3.38% | 2.45% | 5.16% | 3.72% |
| 4 | 2.98% | 2.42% | 5.46% | 4.23% |

- **LightGBM is not better than the logistic regression.** At 1 min it is worse for version 3: -0.93% [-1.45, -0.43]. More freedom does not help with 2 or 3 training days.
- **The direction is still not predicted.** Direction part of LightGBM at 1 min: between -0.24% and 0.00%.
- **ES: the hint is not confirmed.** LightGBM, 3 against 1: -0.12% [-0.44, 0.20]. 4 against 2: +0.09% [-0.24, 0.45].
- **Slow past: no help seen** at 1 min. 2 against 1: -0.24% [-0.94, 0.44].
- **No trade rule earns money**: the mean gain after costs is negative in the 48 cases (2 models, 2 tests, 4 versions, 3 shares). The best one, LightGBM version 3 at 10 s, top 5%: 55.0% of won trades, -0.63 tick [-2.46, 1.21], 229 trades. It is the best of 48, on 8 blocks: not a result.

### Checks
- Separate code (no `src/`): same skill for the 40 chosen models.
- Placebo, 1 min, labels of the training and validation days moved by 2 hours. Skill against the naive model: -1.02% (version 0), -0.20% (version 1), +0.10% (version 3), against 1.27%, 2.57% and 2.45% with the true labels. So no sign of a leak.
- **But the placebo is a warning on the comparisons.** In the placebo, version 1 is still better than version 0 by +0.82% [0.22, 1.42], and version 3 better than version 1 by +0.30% [-0.04, 0.64], without any true link. Probable reason: version 0 learns a false shape of the day, and more features hide a part of this mistake. So a difference below about 1% between two LightGBM versions proves nothing here, even when its interval does not contain 0. The +0.44% of ES in the logistic regression must be read with the same caution.

### Conclusions of phase 6 for NQ
1. The pipeline works, from the messages to the gain after costs.
2. The recent order flow says something about the size of the next move, not about its direction.
3. The features of ES and of the slow past bring nothing that can be proven with one week. It is not a proof that they are useless.
4. **Reference for the transformer, chosen on the validation days and not on the test:** logistic regression, version 3, at 1 min (best validation loss in the two rounds). At 10 s, the best one is not the same in the two rounds: logistic version 3, then LightGBM version 4. The transformer is compared with both.
5. Not done: ES as a target, and the horizons 30 s, 5 min and 15 min. They are exploratory, and one week gives too few windows at 5 and 15 min.

## 2026-12-23: Phase 7, tokenizer, rules fixed before the code

### Decisions (approved by Alexandre)
- **One merged NQ + ES stream.** NQ alone = the NQ rows of the same files.
- **All the messages are kept**, even T, F, then C or M. Events with a trade are 9% of the NQ messages and 22% of the ES ones (02-04): a shorter version would win little context for NQ. To test later.
- **Fine distance**: one number per tick up to 10 ticks, then groups. Several groups above 50 ticks: the median jump of an NQ `M` is 293 ticks.
- **Bounds fitted on 02-03 and 02-04 only**, the training days of both rounds. One set of files. Bounds per market where the two markets have different scales (best size: median 2 contracts for NQ, 21 for ES).

### Five corrections to the first list
1. **The book of a token is the book AFTER its message, not before.** It is known when the message arrives, so it is not a leak. In the middle of an event, the token keeps the book before the event, until `F_LAST`. Reason: a message changes the mid in 14% of the cases for NQ (3% for ES) and one of the two best sizes in 38% (53%). With the book before, the model would always be one message late, and later than the features of phase 6. The distances are still measured from the best price BEFORE the event.
2. **Best bid size and best ask size replace the imbalance of level 1.** 1 against 1 and 10 against 10 have the same imbalance. For a balanced NQ book, the next event moves the mid in 20% of the cases if the smaller size is 1, and 10% if it is 2 (02-04). The imbalance of levels 1 to 5 is kept.
3. **Distance of a T**, missing in the merged file: distance of its price on the side of the orders that are hit. 12% of the NQ T are behind the best price.
4. **Change of size of an M**: smaller, same, larger, against the size left after the fills. It matters mostly for ES.
5. **Time since the last message of the same market**, next to the time since the last message of the merged stream. Without it, the "NQ alone" version would know something about ES. Each model uses only one of the two.

### Fields
- **To predict**: market, action, side, distance, new distance (M), size, time.
- **Details of the message, not predicted**: time since the last message of the same order, orders ahead, change of size, end of event.
- **Context**: spread, best bid size, best ask size, imbalance of levels 1 to 5, mid move made by the message, time of day (30 min).
- In every field, 0 = `[PAD]` and 1 = no value. `[SESSION_START]` is the first token of each session. `[GAP]` and `[ROLL]` have a number, not used this week. No `[MACRO_EVENT]`: the only NFP is on 02-07, a test day, so nothing could be learned.
- A group with less than 0.1% of the tokens is merged with a neighbour. The first and last groups are open, so any value of another day has a number.
- No absolute price, no date, no day of the week.

### Test for phase 9, fixed before any result: does ES help to predict NQ?

| Version | Context | Question |
|---|---|---|
| A. NQ alone | 2048 NQ messages | reference |
| B. NQ + ES, same length | 2048 merged messages | does ES help at equal computing cost? |
| C. NQ + ES, same NQ past | about 3650 merged messages | does ES add information? |

- **Main comparison: C against A.** B against A is the practical question. In B, only about 56% of the messages are from NQ (02-04), so B sees less of the NQ past.
- Same target (NQ), same decisions, same model size, same days. 3 trainings per version with different seeds.
- Main measure: skill at 1 min, 09:30-16:00, as in phase 6. The losses of the next message are not compared: the two streams are not the same.
- Expected: not conclusive with 2 test days. The week validates the method. The answer comes with the 13 weeks.

## 2026-12-23: Phase 7, tokenizer, results

### Delivered
- `src/tokenizer/`, `scripts/build_tokens.py`, `configs/tokenizer/nq_es_v1.yaml`, `configs/tokenizer/vocabulary_v1.json` (in git), `tests/test_tokenizer.py` (17 new tests). Report: `reports/phase7_tokenizer.md`.
- 141,098,987 tokens (5 of them are `[SESSION_START]`), 18 fields of one byte each, and one file of times per session. About 3.7 GB for the week.
- Linux check: 10 to 18 seconds per session, 3.6 GB of memory at most (Monday). C++ is not needed. The 17 new tests pass. Then run on the Mac: 152 passed, 65 seconds in total, same number of tokens, same vocabulary and same report as the Linux check. **Phase 7 is done.**

### Checks (Linux, the 5 sessions)
- **No look at the future, on the real files.** The merged file and the two `book_state` files were cut at one instant, then the tokens were computed again: Thursday 14:37:11, Friday 08:30:02 (NFP), Friday 10:00:00. 0 different value before the cut.
- **The original message is found again.** Separate code (no `src/`), plain replay row by row: each raw value is inside the group of its number. Thursday complete, the first 10 to 13 million messages of the other days. 54.6 million values, 0 error. A mistake added on purpose (mid move late by one token) is seen.
- **No almost empty group.** Every group has at least 0.1% of the tokens it was fitted on. The bounds that are shared by the two markets can be rare in one of them (example: 2 ticks or more better than the best price, 0.01% for ES).
- **Nothing is outside the vocabulary**: the first and last groups are open.

### Seen in the data
- **The books of the training days do not look like those of the other days.** Share of the messages that would have to change group, Wednesday to Friday against Monday and Tuesday: 22 to 36% for the NQ spread, 14 to 38% for the best sizes of ES. The fields of the message itself move much less (14% at most). Monday and Tuesday have wider NQ spreads and thinner ES books. The model of round 1 learns on days that are not like its test day. This is a risk for phase 8, and also the subject of phase 10.
- Reference for phase 8, frequencies only, training days: 11.0 bits per message for NQ, 10.8 for ES (predicted fields, market excluded, one time field). Easy to beat: the real test is against stronger simple models.

### Choices made while coding
- An order already there at the start of the session has no age and no change of size at its first message: the snapshot is not in the merged stream.
- A crossed book (before the open) has no spread.
- The bounds are candidates written in the config, then the small groups are merged. The two sides of a symmetric field (mid move, imbalance) and the two best sizes get the same bounds: up and down are treated in the same way.
- A vocabulary version is never replaced: another content needs another version.

### Limits
- One week. The bounds must be fitted again for the 13 weeks (version 2).
- The heads of phase 8 predict each field alone. The links between fields (action and distance, for example) need a choice in phase 8.
- These are descriptions. Nothing here shows that the price can be predicted.

## 2026-12-23: Phase 8, step 1, simple references and speed test

### Delivered
- References: `src/models/count_tables.py`, `src/training/stream_fields.py`, `src/training/reference_run.py`, `src/evaluation/token_loss.py`, `src/evaluation/reference_report.py`, `scripts/measure_references.py`, `configs/training/references.yaml`. Report: `reports/phase8_references.md`.
- Speed test: `src/models/event_transformer.py` (draft, not trained), `src/training/sequences.py`, `src/training/speed_test.py`, `src/training/speed_report.py`, `scripts/measure_speed.py`, `configs/training/speed_test.yaml`. Run on the Mac, results below.
- 22 new tests (10 for the references, 12 for the transformer), green on Linux. The references take about 2 minutes and 2.2 GB of memory.
- Round 1 only: counted on 02-03 and 02-04, measured on 02-05. Thursday 02-06 is not used, because it is the test day of round 1.

### Results, bits per message on the validation day 02-05 (market excluded)

| Reference | NQ alone | NQ alone, first of event | ES alone | ES alone, first of event |
|---|---|---|---|---|
| Frequencies | 11.34 | 11.20 | 10.42 | 10.87 |
| Frequencies, chained | 9.36 | 9.50 | 9.29 | 9.87 |
| Previous message | 9.70 | 10.29 | 8.58 | 9.70 |
| Previous message, chained | 8.09 | 8.65 | 7.56 | 8.63 |

- Chained = the fields are predicted one after the other (action, side, distance, new distance, size, time), each one knowing the ones before.
- **Chaining wins 1.6 bits for NQ and 1.0 for ES**, with the same past. It is not a better view of the market: it only stops the model from paying several times for the same information.
- **A field without value depends only on the action**: only an M has a new distance, only an N has no size (0 exception on 02-04). One small exception for the side: 194 auction messages on that day. So with chained fields it costs almost nothing, and no special rule is needed in the loss.
- **The middle of the events flatters the score**: with the chained previous message, 8.09 bits on every message of NQ, but 8.65 on the first message of each event.
- The night is harder to predict than the day: 8.85 bits (18:00-03:00) against 7.93 (09:30-10:30), same reference, NQ.
- In the merged stream, knowing the market of the next message costs 0.77 bit on average (weighted by the messages) when the previous message is known.
- The strength of the mix between levels (20) and the keys were chosen once, before the result, and not tuned. A better choice of keys could lower these losses a little.

### Checks
- The frequencies give back the 10.97 (NQ) and 10.77 (ES) bits of phase 7 on the training days.
- Separate code (no `src/`, sorted keys instead of tables): same losses for the action, the distance and the time of NQ, and for the market of the merged stream, on every message and on the first of each event.
- Transformer: a later message does not change an earlier loss, a head never reads its own answer, and the model learns two short sequences by heart.

### Problem on the Mac: the tests were blocked
- `pytest` waited for 2 hours at the first transformer test. The same tests take seconds on Linux.
- Probable cause, not proven: PyTorch, scikit-learn and LightGBM each load their own copy of OpenMP on macOS, and they can block each other in one process.
- The PyTorch tests are now in `tests_torch/`. `pytest` runs them in their own process and stops them after 3 minutes. Rule: never PyTorch and LightGBM in the same script.

### Speed on the Mac (MPS, bfloat16, NQ, chained heads)

| Model | Parameters | Messages per second, context 2048 | Minutes per pass, context 2048 | Minutes per pass, context 3650 |
|---|---|---|---|---|
| Small | 2.4 M | 129,412 | 4.6 | 7.8 |
| Medium | 5.6 M | 66,066 | 9.1 | 15.3 |
| Large | 12.0 M | 42,092 | 14.3 | 23.7 |

- One pass = the 36.1 M messages of NQ on 02-03 and 02-04. Full table: `reports/phase8_speed.md`.
- The GPU gives the same loss as the CPU, and no message sees the future. This check is in float32.
- No slowdown during 3 minutes without a break. More sequences per step do not go faster. At most 12 GB of memory.
- bfloat16 is 1.1 to 1.7 times faster than float32. Its effect on the quality of the training is not measured.
- On the Mac: 163 tests passed (the 12 PyTorch tests count as one), and the references are measured again.
- The report showed hours, rounded to 0.0. It now shows minutes, computed from the same speeds.

### Open, to be decided by Alexandre after the speed test
- Chained or separate heads, choice of the sequences, size, duration and stopping rule, NQ alone or NQ + ES first. The rules are written here before the first real training.

## 2026-12-23: Phase 8, step 2, rules of the pre-training, fixed before the first real training

### Decisions (approved by Alexandre)
1. **Stream**: NQ alone, round 1. Training on 02-03 and 02-04, validation on 02-05. Thursday 02-06 is not read.
2. **Chained heads**: action, side, distance, new distance, size, time. Fields without value stay in the loss, with no special rule.
3. **Size**: small first (2.4 M), then medium (5.6 M). The medium one is kept only if it wins at least 0.05 bit on the validation day. No large model: 3 messages per parameter is too few.
4. **Sequences**: each session is cut in blocks of 2048 messages, and the blocks are shuffled. Each message is seen about once per pass. The cuts move at each pass. No correction for the time of day: 09:30-10:30 weighs 22%, the night (18:00-03:00) 12%, and 09:30-16:00 73%.
5. **Duration**: at most 10 passes, 8 sequences per step, so about 22,000 steps. The validation day is measured every half pass. Stop after 2 passes without a gain of at least 0.005 bit. The best model is kept.
6. **Measure**: every message of the validation day once, with at least 1024 messages of past (except at the start of the session). The references are measured on the same messages.
7. **Success**: at least 0.3 bit below the best reference (previous message, chained), on every message (8.09) and on the first message of each event (8.65). It must also be below the reference in each part of the day.

- The limits of 0.05, 0.005 and 0.3 bit are choices, not results.
- The validation day chooses the size and the stop, so its loss is a little too good.
- The loss is also given by length of the past. If it stops falling after a few hundred messages, a context of 2048 does not help to predict the next message.
- Before the real training: the model must learn a small piece by heart, in float32 and in bfloat16.

### Code of the pre-training, and settings fixed before the first real training
- Delivered: `scripts/check_memory.py`, `scripts/pretrain.py`, `scripts/report_pretraining.py`, `configs/training/pretraining.yaml`, in `src/training/`: `blocks.py`, `stop_rule.py`, `optimizer.py`, `message_validation.py`, `pretraining_run.py`, `memory_check.py`, `pretraining_results.py`, `device.py`, and `src/evaluation/pretraining_report.py`. 15 new tests in `tests_torch/`.
- Settings: AdamW, highest learning rate 0.001, warm-up of 500 steps, then half a cosine down to 0.0001 at pass 10, weight decay 0.01, gradients limited to 1, bfloat16, seed 1.
- One save every half pass. A stopped training goes on with the same command, and gives exactly the same weights as one that was not stopped (test on the CPU).

**Tries for the learning rate** (Linux, CPU, small model, context 512, 4 passes on 0.7 M NQ messages of 02-04, measured on the next 0.17 M messages of 02-04). The validation day is not used.

| Learning rate | Every message | First of event |
|---|---|---|
| 0.0003 | 7.94 | 8.31 |
| 0.001 | 7.60 | 7.98 |
| 0.003 | 7.50 | 7.87 |
| Best reference, same messages | 8.21 | 8.61 |

- 0.001 is kept, although 0.003 is better here. This try has 1,224 steps, the real training about 22,000: a high rate helps a short training most, and is less stable in a long one. This is a judgement, not a result.
- These numbers are not a result of phase 8: training and measure are a few minutes apart on the same day.

**Checks**
- The model learns 2,048 messages by heart (CPU): from 23.1 to 0.00 bits, in float32 and in bfloat16. To run on the Mac too.
- Separate code (no `src/`): the transformer is computed by hand from the saved weights. Same loss: 7.598 on every message, 7.984 on the first of each event.
- Real sizes: about 2,200 steps per pass. The validation counts each of the 12,969,180 NQ messages of 02-05 once.

## 2026-12-23: Phase 8, step 3, small model trained on the Mac

### Results on the validation day 02-05 (NQ alone, 12,969,180 messages, bits per message)

| | Small transformer | Best reference | Gain |
|---|---|---|---|
| Every message | 6.159 | 8.090 | 1.931 |
| First message of each event | 6.643 | 8.651 | 2.008 |

- **All the rules of success are reached**: more than 0.3 bit below the reference on both lines, and below it in the 6 parts of the day (gain of 1.8 to 2.3 bits). Report: `reports/phase8_pretraining.md`.
- The largest gains are in the distance (0.69 bit) and in the time (0.56 bit).
- **No sign of learning by heart**: training 6.200, validation 6.159 at the last measure.
- 10 passes, 22,020 steps, about 55 minutes. The stop rule was never used, and the last pass still wins a little (0.006 bit). The learning rate is almost at its lowest value there, so this does not say what a longer training would give.
- **The next message depends mostly on the recent past**: 7.86 bits with 1 message read, 6.33 with 21 to 50, 6.18 with 201 to 500, 6.16 with 1,501 to 2,048. After about 500 messages, the gain is 0.02 bit. It says nothing about the past needed to predict the price at 1 min.

### Checks (the result looks very good, so a leak was searched first)
- Separate code (no `src/`), transformer computed by hand from the saved weights, 400 sequences spread over the day: 6.155 +/- 0.042 bits, against 6.159 for the full day.
- 60 predictions made again with the data really cut before the message to guess: same losses (largest difference 0.00003 bit).
- With the past of another moment of the day, the loss goes up to 17.0 bits: the model does use the past.
- On the Mac: the model learns by heart in float32 and in bfloat16 (0.00 bit).

### What it does not prove
- Nothing about the price. A good part of the gain can come from the habits of the trading programs (typical times and distances). Phase 9 is the test.
- One validation day, one seed. The reference reads only one message, so it is not a strong opponent.

### Next
- The medium model, with the same settings. It is kept only if it wins at least 0.05 bit.

### Order of the next steps (approved by Alexandre)
1. Medium model, then choice of the size.
2. Phase 9 with the simple version (2048 messages, no summary).
3. Then the 250 summaries, with exactly the same test as in phase 9. The difference says if they help.
- Reason: after about 500 messages, the past almost stops helping to predict the next message. So the summaries must be judged on the price, not on the next message.
- The rules of the test of the summaries are written here before any result of phase 9.

## 2026-12-23: Phase 8, step 4, medium model, and choice of the size

### Results on the validation day 02-05 (NQ alone, bits per message)

| | Small (2.4 M) | Medium (5.6 M) | Best reference |
|---|---|---|---|
| Every message | 6.159 | 5.986 | 8.090 |
| First message of each event | 6.643 | 6.457 | 8.651 |

- **Size kept: medium.** It wins 0.173 bit against the small one, and 0.05 were needed. All the rules of success are reached.
- 22,020 steps, about 1 h 47. Training 5.984, validation 5.986: no learning by heart, but the margin is smaller than for the small model (6.200 and 6.159).
- The large model is not tried: the rule was fixed before (too few messages per parameter).
- Same picture for the past: 6.006 with 201 to 500 messages read, 5.987 with 1,501 to 2,048.
- Separate code (no `src/`): 5.982 +/- 0.040 on 400 sequences, and same losses when the data is really cut before the message to guess.
- **Phase 8 is done for NQ alone, round 1.** Round 2 (training 02-03 to 02-05, validation 02-06) uses the same settings and this size: `configs/training/pretraining_round2.yaml`, to run on the Mac. Nothing is chosen on 02-06, except the moment of the stop.
- These losses say nothing about the price.

## 2026-12-23: Phase 8, step 5, round 2, NQ alone

- Medium model, training 02-03 to 02-05, validation 02-06, same settings as round 1. 29,930 steps, about 2 h 20 on the Mac. Report: `reports/phase8_pretraining_round2.md`.
- **Every message: 5.868 bits, reference 8.129. First message of each event: 6.300, reference 8.658.** All the rules of success are reached, in the 6 parts of the day too.
- The gain against the reference is 2.26 bits, against 2.10 in round 1. The day is not the same, so this does not prove that one more training day helps.
- Training 5.895, validation 5.868: no learning by heart. The stop rule was never used.
- Separate code (no `src/`): 5.879 +/- 0.037 on 400 sequences, and same losses when the data is really cut before the message to guess.
- **The two models of NQ alone are ready for phase 9** (one seed). Friday 02-07 was not read.

## 2026-12-23: Phase 9, step 1, rules of the probing, fixed before any code and any result

### Question
- The transformer of phase 8 is frozen. At each decision (one per second), its state vector (256 numbers) after the last known NQ message goes into a logistic regression with 3 classes: up, down, neither. Does this vector help to predict NQ?

### Decisions (rules proposed by Alexandre, additions proposed by Claude, choice left to Claude by Alexandre)
1. **Four models, same decisions.** P0 = version 0 of phase 6 (time, calendar, spread, barrier). P1 = P0 + vector. P2 = version 3 of phase 6 + vector. Control = P0 + vector of a transformer that was never trained.
2. **Main test**: P1 against the logistic version 3, 1 min, 09:30-16:00. **Second test**: 10 s, 09:30-10:30, against the logistic version 3 and LightGBM version 4. Version 3 also reads ES, so the test is a little hard for P1. This is wanted.
3. **Secondary questions**: P1 against version 1 (learned against hand-made, same NQ past). P2 against version 3 (does the vector add something?). P1 against the control (is the pre-training useful?). No other comparison is used for a conclusion.
4. **Same method as phase 6**: two rounds, settings chosen on the validation day, mirror rows, skill (log loss) first, size part and direction part, gain after costs second, blocks of 15 min, placebo.
5. **The 250 summaries come later, with exactly the same test.** They are kept only if they beat P1 at 1 min with the success rule below. Then 2 more seeds must confirm it.

### Additions
- **Success rule, for the main test and for the summaries**: difference of at least 1 point of skill, interval that excludes 0, and a positive difference in each of the two rounds. If not: "not proven". Reason: in phase 6, the placebo gave +0.82% [0.22, 1.42] without any true link. An interval that excludes 0 is not enough.
- **Penalties**: 0.0001, 0.001, 0.01, 0.1 and 1.0 for P1, P2 and the control. 1.0 is new: P1 has 261 inputs for about 2,740 windows without overlap in round 1. P0 and versions 1 and 3 are the saved predictions of phase 6, not trained again.
- **One vector only**: the output of the last layer, at the last NQ message with `ts_recv_ns` <= `decision_ts_ns`, after 2048 NQ messages. No other layer is tried: keeping the best one would be multiple testing.
- **One control for the two rounds**: same architecture, seed 1. It learns nothing, so it does not depend on the round.
- **Mirror**: sides A and B exchanged, best bid and best ask sizes exchanged, imbalance and mid move with the other sign, then the transformer reads the messages again. Training days only.
- **Placebo**: labels of the training and validation days moved by 2 hours, for P0, P1 and version 3, at 1 min.
- Round 1 = model `nq_round1` with `labels_round1`. Round 2 = model `nq_round2` with `labels`. The vectors of the two models cannot be compared.

### Checked on the data before the code
- About 82,190 decisions per session, the same for the two label folders. All of them have at least 2048 NQ messages before them.
- 09:30-16:00: the last NQ message is 9 to 15 ms old (median), 0.65 s at most.

### Expected
- "Not proven" is the most probable result: version 3 has a skill of 3.38%, so P1 needs about 4.4%.
- Known risk: one of the two strongest features of phase 6 is the time of the last 2048 messages, but the transformer uses almost nothing older than 500 messages. It may have lost this information.

## 2026-12-23: Phase 9, step 2, code of the probing, before any result

### Delivered
- Vectors (PyTorch): `src/tokenizer/mirror.py`, `src/training/state_vectors.py`, `src/training/vector_file.py`, `scripts/extract_vectors.py`, `configs/training/state_vectors.yaml`.
- Regressions (no PyTorch): `src/training/probing_run.py`, `src/evaluation/probing_report.py`, `scripts/run_probing.py`, `configs/models/nq_probing.yaml`. Small changes in `logistic.py` and `baseline_report.py`, to use the same code as phase 6.
- 9 new tests in `tests/test_probing.py`, 4 in `tests_torch/`. Green on Linux with the tests of the baseline. The full `pytest` is to be run on the Mac.
- Both scripts go on after a stop. The vectors of the week take about 1.9 GB.

### Checks on the real data (02-06, Linux, CPU)
- Separate code (no `src/`), transformer and mirror computed by hand from the saved weights: same vectors for 12 random decisions, normal and mirror, for the two models (largest difference 0.00003 standard deviation, float32).
- Erasing all the messages after the decision, or all those older than 2048 messages, changes nothing. Erasing the last known message changes the vector.
- bfloat16 adds a small noise: about 3% of the spread of a number between decisions, 0.1% of its variance. It is kept, because the model was trained like this.
- The complete regression and the report were tested on one day, with false vectors (context of 64 messages) and the same day for training, validation and test. These numbers are not a result, and no setting was changed after them. The skill of the report is equal to the one of a separate code.

## 2026-12-23: Test of ES, first trainings, rules fixed before any result

### Decision (choice left to Claude by Alexandre)
- One night of computing is free, so the first trainings of the ES test start now, before the results of phase 9. The rules of the test do not change (2026-12-23, phase 7): C against A, 3 seeds per version, round 1 first.
- **Order**: C seed 1, then A seed 2, then A seed 3. B later.
- Reason: the seeds of A say how much the skill moves by luck. If this is larger than the effect of ES that we look for, the 40 to 50 hours that are left are not worth it with this week of data.
- **C alone, with one seed, gives no conclusion.** Its loss on the next message is never compared with the one of A: the two streams are not the same.

### Settings
- C: merged stream, context 3650, medium model (6.0 M parameters), 8 sequences per step. So about 16,000 NQ messages per step and 2,230 steps per pass, like A. All the other settings are those of `pretraining.yaml`.
- Configs: `pretraining_nq_es_c.yaml`, `pretraining_seed2.yaml`, `pretraining_seed3.yaml`.
- Estimated from the measured speeds: 5 h for C, 1 h 50 for each seed of A. The speed of C was measured with 4 sequences per step, not 8.
- Checked on Linux: C runs on real tokens and its loss falls (8 steps), and a test counts every message of the two markets once.

## 2026-12-24: Phase 9, step 3, results of the probing

### Run on the Mac (night of 2026-12-23)
- `pytest`: 172 passed. Vectors: 22 passes of about 4 min, 1 h 27. Regressions, placebo and report: about 9 min. Report: `reports/phase9_probing.md`.
- Tries: 5 penalties x 3 models x 2 horizons x 2 rounds = 60 models, and 30 for the placebo. The rules and the settings were not changed after the result.

### Results (2 test days, 02-06 and 02-07)

| Skill against the naive model | Main test (1 min, 09:30-16:00) | Second test (10 s, 09:30-10:30) |
|---|---|---|
| P0, no order flow | 1.18% [0.42, 2.01] | 1.48% [0.45, 2.51] |
| V1, hand-made, NQ | 2.94% [1.82, 4.14] | 4.78% [2.12, 8.10] |
| V3, hand-made, NQ + ES | 3.38% [2.09, 4.78] | 5.16% [3.04, 7.89] |
| P1, state vector | 2.93% [1.60, 4.28] | 4.62% [1.92, 8.06] |
| P2, V3 + state vector | 3.23% [1.89, 4.63] | 5.68% [3.03, 9.09] |
| Control, never trained | 2.26% [0.88, 3.78] | 4.16% [1.90, 6.66] |

- **Main test: not proven.** P1 against V3: -0.45% [-1.10, 0.20], negative in the two rounds.
- **Second test: not proven.** P1 against V3: -0.55% [-1.49, 0.38]. P1 against LightGBM V4: +0.39% [-0.99, 1.74].
- P1 against V1: -0.01% [-0.59, 0.56] at 1 min. The learned vector does as well as the 14 hand-made features of the same past, not better.
- P2 against V3: -0.15% [-0.60, 0.30] at 1 min, +0.52% [-0.13, 1.25] at 10 s. The vector adds nothing that can be proven.
- **P1 against the control: +0.67% [-0.01, 1.42] at 1 min.** The pre-training probably helps a little, but it is not proven. An untrained transformer already does better than P0: 256 random mixes of the last messages contain information.
- **All the skill is still in the size.** Direction part of P1: -0.05% [-0.13, 0.04]. AUC of the direction: 0.505 and 0.503.
- **No trade rule earns money.** The mean gain after costs is negative in the 18 cases, between -1.7 and -5.2 ticks per trade.
- Placebo: every model between -0.09% and -0.22%, and all the differences close to 0. No sign of a false gain.

### Checks
- Separate code (no `src/`): same skill for all the models, same differences and same intervals (0.03 point at most).
- The vectors written by the Mac are those computed by hand from the weights (12 decisions, two models): difference of 4% of the spread, which is the bfloat16 noise. So the negative result does not come from vectors that are wrong or shifted.

### Why the vector does not win: one measured reason (exploratory, seen after the result)
- A linear regression tries to find the hand-made features back in the vector of round 1. Trained on 02-03 and 02-04, measured on 02-05.

| Share explained (R2) | Trained | Untrained |
|---|---|---|
| Duration of the last 2048 messages | 0.40 | 0.25 |
| Range of the price during these messages | 0.37 | 0.20 |
| OFI of these messages | 0.24 | 0.07 |
| Imbalance of level 1, now | 0.91 | 0.92 |
| Spread, now | 0.87 | 0.62 |

- The vector knows the present well, and the last seconds badly. The next message does not need them, so the pre-training does not keep them. The strongest feature of phase 6 is one of them. This agrees with the risk written before the test, but it is not a proof of the cause.

### Conclusions
1. A state vector trained to predict the next message is not better than a few good hand-made features, with one week and a linear probe. **The central hypothesis is not confirmed so far.** It is not rejected either: fine-tuning and longer contexts are not tested.
2. What 2 test days can see: the interval of P1 against V3 is about +/-0.65 point. With 10 test days it would be about +/-0.3 (computed, if the days are alike). More architectures on this week will mostly give "not proven".

## 2026-12-24: Test of ES, models trained during the night

| Model, round 1 | Validation 02-05, bits per message | First of event | Time |
|---|---|---|---|
| A, NQ alone, seed 1 | 5.986 | 6.457 | 1 h 47 |
| A, NQ alone, seed 2 | 6.000 | 6.472 | 1 h 46 |
| A, NQ alone, seed 3 | 5.986 | 6.457 | 1 h 47 |
| C, NQ + ES, seed 1 | 6.458 | 7.236 | 5 h 21 |

- The seed changes the loss of A by 0.014 bit at most: small against the 0.173 bit between the small and the medium model.
- C also predicts the market of the message and reads another stream: its loss is not comparable with the one of A.
- C: training 6.301, validation 6.458. The distance is larger than for A (5.988 and 6.000 for seed 2). It can come from the day or from learning by heart. To watch.
- What the seed changes for the price is not measured yet: the vectors of these models are not computed.

## 2026-12-24: Seeds and ES on the price, rules fixed before any result

### Question
- Three models of NQ alone differ only by their seed. How much does the skill on the price move by luck? Is the first model with ES (C) above this luck?

### Rules (order of the steps proposed by Claude, started by Alexandre)
- **Round 1 only**: training 02-03 and 02-04, validation 02-05, test 02-06. No model of round 2 exists for these seeds.
- **Four models**: A1, A2, A3 (NQ alone, seeds 1 to 3) and C1 (NQ + ES, seed 1). Each one = P0 + its state vector. Same regression, same 5 penalties, same mirror and same decisions as in the probing.
- **Vector of C**: state after the last message of the merged stream (NQ or ES) with `ts_recv_ns` <= `decision_ts_ns`, after 3650 merged messages. The mirror exchanges up and down in the two markets.
- **Measure**: skill at 1 min, 09:30-16:00. 10 s, 09:30-10:30 is shown too, but nothing is decided on it (4 blocks).
- **Luck** = highest skill of A minus lowest skill of A.
- **Decision**: the other trainings of the ES test (C seeds 2 and 3, then B) are done on this week only if C1 is at least 1 point above the mean of the three A, and above the best A. If not, the test of ES waits for the 13 weeks.
- One test day and one seed of C: this decides how to use the computing time. It can not prove that ES helps, or that it does not.
- No placebo and no trades here: the pipeline is the one already checked.

### Code, before any result
- `src/evaluation/seed_report.py`, `scripts/run_probing_seeds.py`, `configs/models/nq_probing_seeds.yaml`, `configs/training/state_vectors_seeds.yaml`. 2 new tests. The extraction code did not change.
- Separate code (no `src/`), 6 decisions of 02-06: same vectors for C, normal and mirror. The report was tested with false vectors on one day: not a result.
- A1 is fitted again: its skill at 1 min must be the 3.43% of P1 in round 1. This is a check.

## 2026-12-24: Shorter horizon, and a new shape for the summaries (no summary trained yet)

### Is 10 s easier than 1 min? (exploratory, saved predictions of the logistic version 3, test days already read)

| NQ | Skill | Direction part | AUC direction, 02-06 / 02-07 | Break-even |
|---|---|---|---|---|
| 10 s, 09:30-16:00 | 5.10% [3.82, 6.49] | 0.04% [-0.01, 0.10] | 0.517 / 0.527 | 64.3% |
| 1 min, 09:30-16:00 | 3.38% [2.07, 4.77] | -0.12% [-0.22, -0.03] | 0.504 / 0.488 | 56.1% |
| 10 s, 09:30-10:30 | 5.16% [3.04, 7.89] | 0.06% [-0.06, 0.18] | 0.506 / 0.544 | 60.3% |
| 1 min, 09:30-10:30 | 4.08% [1.90, 6.69] | -0.16% [-0.33, -0.01] | 0.490 / 0.485 | 54.3% |

- 10 s looks easier to predict, but the gain is in the size. The direction part is not different from 0. The needed hit rate is higher.
- 10 s on 09:30-16:00 has 52 blocks against 8 for 09:30-10:30: a much better test of the signal.

### Summaries: blocks that grow with the distance (idea of Alexandre, numbers proposed by Claude)
- It replaces the 250 blocks of 2048 messages, before any result on summaries. Reason: for a short horizon, the near past matters more.
- After the last 2048 messages: 40 blocks of each size 16, 32, 64, 128, 256 and 512, from the nearest to the oldest. 240 summaries, 40,320 messages, about 1 min 15 to 2 min 15 of past at 09:30-16:00.
- One shape only is tested. The order of the steps (fine-tuning first) and the success rule do not change.

## 2026-12-24: Seeds and ES on the price, results

- Run on the Mac: vectors 1 h 40, regressions 3 min. 5 penalties x 4 models x 2 horizons = 40 models. Report: `reports/phase9_seeds.md`.

| Skill, test day 02-06 | A1 | A2 | A3 | Mean of A | C1 (NQ + ES) | V3 |
|---|---|---|---|---|---|---|
| 1 min, 09:30-16:00 | 3.43% | 3.48% | 3.60% | 3.50% | 3.69% | 3.77% |
| 10 s, 09:30-10:30 | 5.98% | 6.16% | 5.58% | 5.90% | 6.03% | 5.93% |

- **The luck of the seed is small at 1 min: 0.17 point.** At 10 s: 0.58 point, on 4 blocks only.
- **ES: the rule is not reached.** C1 is above the best A, but only 0.19 point [-0.28, 0.64] above the mean, and 1 point was needed. On the validation day, C1 is worse than the three A (1.0491 against 1.0426 to 1.0446).
- **Decision, as written before the result: no other training with ES on this week.** The test of ES waits for the 13 weeks. This does not say that ES is useless.
- None of the four models beats V3 at 1 min. So the result of the probing does not come from a bad seed.
- Checks: A1 gives the 3.43% of P1. Separate code (no `src/`): same skill for the four models, and same difference between C1 and the mean of A.

## 2026-12-24: Phase 9, fine-tuning, rules fixed before any code and any result

### Decisions (approved by Alexandre)
1. **Start**: the medium models of NQ alone, `nq_round1` and `nq_round2`. All the weights can move. Input of the answer: the state after the last known message (2048 messages of past) and the 5 features of P0. Two answers, 10 s and 1 min, each one a linear layer with 3 classes. Loss = mean of the two log losses.
2. **Main test**: 10 s, 09:30-16:00 (52 blocks), against the logistic version 3 (5.10%). **Second test**: 1 min, same hours, against the same version (3.38%).
3. **Success rule**: at least 1 point of skill, interval that excludes 0, positive in each round. If not: "not proven".
4. **Against overfitting**: one decision every 5 s, with another start at each pass, mirror rows, small learning rate, at most 3 passes, stop on the validation day.
5. **Control**: the same training from random weights. Does the pre-training help?

### Settings fixed now (usual choices made by Claude, not tuned)
- 32 decisions per step. Learning rate 0.00003 for the pre-trained transformer, 0.001 for the answers. For the control, 0.0003 for the transformer: with 0.00003, random weights would almost not move, and the control would be too weak.
- Warm-up of 200 steps, then half a cosine down to 10%. Weight decay 0.01, gradients limited to 1, bfloat16, seed 1.
- The validation day is measured every quarter of a pass, one decision every 5 s, whole session. For each horizon, the weights with the best validation loss are kept. Stop when neither horizon has improved during one whole pass.
- The final probabilities are computed on every decision of the validation and test days. The test day is read once, by the kept weights.

### Secondary questions
- Fine-tuned against P1 (is it better than the frozen vector?). Fine-tuned against the control (does the pre-training help?).

### Limits known before
- The two test days have been read several times, and the main test (10 s, 09:30-16:00) was chosen after seeing that the signal is stronger there. So a success must be confirmed on new weeks.
- No placebo now, because it costs a whole training. If the success rule is reached, a placebo is made before any conclusion.

### Code of the fine-tuning, before any result
- `src/models/decision_transformer.py`, `src/training/decision_day.py`, `src/training/finetuning_run.py`, `src/evaluation/finetuning_report.py`, `scripts/run_finetuning.py`, `scripts/report_finetuning.py`, `configs/training/finetuning.yaml`, `configs/models/nq_finetuning_report.yaml`. 3 new tests in `tests/`, 6 in `tests_torch/`.
- The parts of `logistic.py` that do not use scikit-learn are now in `src/models/decision_inputs.py`, because PyTorch and scikit-learn must not be in the same script. Nothing else changed there.
- Training decisions have a label at the two horizons. The predictions cover the same decisions as phase 6.
- Checked on Linux with a few decisions of 02-06 (used on every place, so not a result): the loss falls. Separate code (no `src/`): same probabilities, 0.002 of difference at most (bfloat16).
- Estimated on the Mac: at most 5 h for the fine-tuned model and 5 h for the control, the two rounds together. Less if the stop rule is used.

## 2026-12-25: Phase 9, fine-tuning, results

- Run on the Mac: about 7 h 15 for the 4 trainings. All of them were stopped by the stop rule, before the third pass ended. Report: `reports/phase9_finetuning.md`. No setting was changed after the result.

| Skill, 09:30-16:00, 52 blocks | 10 s (main test) | 1 min (second test) |
|---|---|---|
| V1, hand-made, NQ | 4.68% [3.43, 5.97] | 2.94% [1.82, 4.14] |
| V3, hand-made, NQ + ES | 5.10% [3.83, 6.49] | 3.38% [2.09, 4.78] |
| P1, frozen transformer | 4.52% [3.13, 5.95] | 2.93% [1.60, 4.28] |
| Fine-tuned | 4.43% [3.20, 5.78] | 2.54% [1.30, 3.85] |
| Control, from random weights | 2.50% [1.11, 3.96] | 2.18% [0.84, 3.68] |

- **Main test: not proven, and worse than V3**: -0.67% [-1.18, -0.20] at 10 s, negative in the two rounds. Second test: -0.84% [-1.63, -0.10].
- **The fine-tuning does not beat the frozen vector**: -0.09% [-0.57, 0.39] at 10 s, -0.39% [-0.98, 0.16] at 1 min.
- **The pre-training helps at 10 s**: fine-tuned against control +1.93% [1.24, 2.88], positive in the two rounds. The rule is reached for this secondary question. Limits: one seed, the control has another learning rate, and more passes could help it. At 1 min it is not proven: +0.35% [-0.41, 1.20].
- The direction is not predicted (AUC 0.517 and 0.513 at 10 s). No trade rule earns money.
- **Overfitting comes early**: the best weights are found after 0.5 to 1.25 passes. After that, the training loss falls and the validation loss does not. The validation loss also jumps by 0.01 to 0.02 between two measures.
- Checks: separate code (no `src/`) gives the same skills and the same intervals. The mean of the fine-tuned model and V3 is not better than V3 (-0.06% at 10 s, computed after the result, exploratory).

### Conclusions of phase 9 on this week
1. Three ways to use the transformer (frozen, with ES, fine-tuned) do not beat a logistic regression with 34 hand-made features and the barrier.
2. What works: the pre-training gives a representation about as good as the 14 hand-made features of the same past, and much better than the same network without pre-training at 10 s.
3. Probable reason, not proven: 2 or 3 training days are only about 16,000 to 25,000 independent windows of 10 s, for 5.3 million weights. The next messages are plentiful, the labels are not.
4. **No other architecture is tried on this week**: the two test days have been read too many times.

## 2026-12-25: Phase 10 on the prototype week, rules fixed before any code and any result

### Question
- The market changes from day to day. When a new day arrives, how should the model be updated? Does an update make it better on the next day, and does it forget the old days?
- **Goal of this week: test the code and the method.** No research conclusion: there are only two test days.

### Decisions (approved by Alexandre)

| | Old days (already learned) | Update day | Measure day | Start | Full retraining |
|---|---|---|---|---|---|
| Step 1 | 02-03, 02-04 | 02-05 | 02-06 | `nq_round1` | `nq_round2`, already trained |
| Step 2 | 02-03 to 02-05 | 02-06 | 02-07 (NFP) | `nq_round2` | new training on 02-03 to 02-06, 10 passes |

1. **Stream**: NQ alone, medium model, context 2048, loss of the next message in bits. Lower is better.
2. **Methods.** Frozen: no update. Naive: the new day only. Replay: the new day and as many old messages, drawn again at each pass in all the old days. Retrained: from random weights, on all the days.
3. **Control, added on 2026-12-25: old days only.** Same number of steps and same settings as the naive update, but on the old days. Reason: the two start models were still improving a little at their last pass. So an update can win only because it trains longer. **Adaptation = naive against this control**, and not only naive against frozen.
4. **Settings tried at step 1 only**: learning rate 0.0001 and 0.0003, with 1, 2 or 4 passes on the new day. So 6 tries for naive and 6 for replay, each method chooses its own. Choice on 02-06, every message. If several settings are within 0.005 bit of the best one, the cheapest is kept: fewer passes, then the lower learning rate. The same settings are used at step 2.
5. **02-07 is read only after this choice**, by a script that cannot change the settings. No model is stopped or chosen on 02-07. The full retraining keeps its last pass.
6. **Three seeds at step 2** for naive, replay and control. The seed changes the blocks and their order, not the start. The result of a method is the mean of its 3 seeds. Luck = highest minus lowest seed. The 0.014 bit of phase 9 comes from trainings from random weights: it may not be the right size for a small update.
7. **Measures.** Adaptation: bits on the measure day. Forgetting: bits on the old days after the update, minus before. Cost: minutes of training. The first message of each event is also shown.
8. **Intervals**: 95%, blocks of 15 min, on the difference of bits per message, 10,000 draws. They describe the luck inside one day, not from one day to another.
9. **No measure on the price this week.** It was in the first plan, only to test the code. Removed, because it would read the two test days again, and phase 9 says that no other model is tried on the price this week. The code of the probing is already tested.

### Settings fixed now (usual choices made by Claude, not tuned)
- An update starts from the weights of `best.pt` with a new optimizer. Warm-up of 100 steps (one pass on 02-05 is only about 790 steps), then half a cosine down to 10% at the end of the update. 8 sequences per step, weight decay 0.01, gradients limited to 1, bfloat16, seed 1.
- Replay draws blocks of 2048 messages and not single messages, because the model needs a real past. It costs two times the naive update.
- The full retraining has exactly the settings of `pretraining_round2.yaml`.

### Checked before the code
- The best models of the two rounds are those of the last pass (steps 22,020 and 29,930). So 02-06 did not help to choose `nq_round2`: the reference of step 1 has no advantage from this side.

### Limits known before
- Step 1: the gain of the chosen setting is a little too good (best of 6, chosen and measured on the same day). Step 2 is the honest measure.
- 02-07 is a special day (NFP). One day cannot say if a method is better in general.
- The old days are training days. So forgetting is measured on messages that the model has already learned.
- Estimated on the Mac: about 9 h at most, with a restart possible after a stop.

### Code of phase 10, before any result
- `src/continual/` (`update_blocks.py`, `setting_choice.py`, `update_run.py`, `block_validation.py`, `day_measure.py`, `model_names.py`, `experiment.py`), `src/evaluation/continual_report.py`, `scripts/run_continual.py`, `scripts/report_continual.py`, `configs/continual/prototype.yaml`. 6 new tests in `tests/`, 6 in `tests_torch/`.
- One change in `pretraining_run.py`: the step of training is now a function (`learn_from_blocks`), used by phases 8 and 10. The computation is the same.
- One save every 1,000 steps, about 4 minutes. 02-07 is opened only after the choice of the settings (tested).
- **Checks on Linux**: with the same days, the full retraining gives exactly the weights of the code of phase 8. A stopped update gives exactly the weights of one that was not stopped.
- Whole experiment tested on small pieces of 02-03 to 02-06 (about 80,000 NQ messages per day, 2 minutes of market each). 02-07 was not read. These numbers are not a result, and no setting was changed after them.
- Separate code (no `src/`), transformer and AdamW written by hand, in float32: same loss (5.8470 bits) and same weights after an update (0.04% of the size of the update).
- **bfloat16 adds about 0.002 to 0.003 bit to every loss** on these pieces (CPU). It is almost the same for all the models, so it nearly disappears in the differences: 0.0006 bit left at most in the 4 differences checked. A smaller difference between two methods means nothing.
- The report checks that the losses of phase 8 are found again: `nq_round1` on 02-05 (5.986) and `nq_round2` on 02-06 (5.868).
- To run on the Mac: `pytest`, then the experiment.

## 2026-12-25: Phase 10 on the prototype week, results

- Run on the Mac: all the trainings and measures in one go. No setting was changed after a result. Report: `reports/phase10_prototype.md`.
- Settings chosen on 02-06: naive 0.0001 and 2 passes, replay 0.0003 and 4 passes. The control has the settings of naive.

| Bits per message | Step 1, measured on 02-06 | Step 2, measured on 02-07 | Forgetting, step 1 | Forgetting, step 2 | Minutes, step 2 |
|---|---|---|---|---|---|
| Frozen | 6.008 | 6.124 | 0 | 0 | 0 |
| Control, old days only | 6.000 | 6.116 | -0.016 | -0.013 | 6 |
| Naive | 5.957 | 6.082 | +0.086 | +0.056 | 6 |
| Replay | 5.902 | 6.066 | +0.002 | +0.005 | 25 |
| Retrained | 5.868 | 6.037 | -0.033 | -0.026 | 158 |

### What is seen on these two days
- **The new day helps.** Naive against control: +0.042 [0.026, 0.060] at step 1 and +0.034 [0.027, 0.041] at step 2. Training longer on the old days wins only 0.007 to 0.009 bit.
- **Naive forgets, replay almost does not.** Naive loses more on the old days than it wins on the next day, at the two steps.
- **Replay is better than naive on the next day too**: +0.017 [0.015, 0.019] at step 2. It gets 67% of the gain of the full retraining for 16% of its minutes. Step 1 gives 76%, but its setting was chosen on the same day.
- **The full retraining is the best everywhere**: 0.029 bit better than replay at step 2.
- **The luck of the seed is very small**: 0.0016 bit at most on the measure day, 0.0011 on the old days.
- At step 1, naive wins mostly outside 09:30-16:00. From 09:30 to 16:00, against the control: +0.015 [-0.007, 0.035], not proven. At step 2: +0.032 [0.025, 0.040]. (Exploratory, seen after the result.)

### What is not proven
1. **Replay against naive is not a fair duel.** Replay kept a higher learning rate and has 4 times more steps. At step 1, with the same steps and the same learning rate, replay still wins 0.014 to 0.034 bit in the 4 possible pairs (exploratory). Not checked at step 2.
2. **Replay has no control with its own settings.** So "replay against control" mixes the new day with a longer training.
3. **New or recent?** The control reads messages that were already learned, and naive reads messages never seen. So the gain can come from any new day, and not from the most recent one. This is the real question of continual learning, and this week cannot answer it.
4. The best setting of replay is at the edge of the grid (4 passes, 0.0003). A longer update could be better. No other setting is tried on this week.
5. Two days, one of them with an NFP. Nothing about the price.

### Checks
- The losses of phase 8 are found again: 5.986 and 5.868.
- Separate code (no `src/`): same differences, same intervals (0.001 bit of difference at most, from the random draws).
- Transformer by hand in float32, with the weights of the Mac, on two complete blocks of 15 min (02-03 and 02-07, 107,394 messages), 5 models: same messages, same order of the models.
- **Correction on bfloat16.** The Mac gives 0.002 to 0.006 bit more than float32, and up to 0.003 bit stays in the differences between two models. So **a difference below 0.003 bit means nothing**, and not 0.0006 as measured on the small pieces. The conclusions above do not change, but the forgetting of replay at step 1 (0.002) is simply "close to 0".

### Conclusions
- **The code and the method work.** This was the goal of the week.
- For the 13 weeks (proposed, to be approved before the code): (a) one control for each method, with its own settings and steps. (b) One more control: an update on an older week that the model has never seen, against the most recent week. It separates "new" from "recent". (c) Replay with more passes in the grid. (d) Measures in float32 if the time allows it.

## 2026-12-25: Price of the 13 weeks, script (nothing is bought)

- `scripts/estimate_weeks.py`, `configs/downloads/full_period_weeks.yaml`, `src/ingestion/week_estimate.py`, `src/calendars/contracts.py`. Only free calls of Databento. This script cannot buy or download. To run on the Mac: the key stays there.
- `src/calendars/contracts.py` has the roll rule: new contract from the Monday before the third Friday of the expiry month. No week of the plan has a roll in the middle.
- Each week starts on Sunday 00:00 UTC and ends on Friday 17:30 New York (it was 17:00 for the prototype week), to get the cancels of the last close.
- The report gives the price per week and per market, the part of the Sunday, the days with a known problem, and the total without the training weeks of the removal order.
- The Sunday of the prototype week is already on the disk, with its CME snapshot. Nothing to buy for this week.
- Databento issue tracker, checked again on 2026-12-25: the problem of the Sunday snapshots since 2025-12-07 is still listed as not fixed.
- `create_client` moved from `scripts/download_databento.py` to `src/ingestion/databento_client.py`. 5 new tests, green on Linux.

### Prices given by Databento (2026-12-25, nothing is bought)
- Report: `reports/estimate_full_period.md`. **13 weeks: $226.00** (NQ $136.28, ES $89.72), against $172 estimated. The price per message did not change: the weeks of 2026 have more messages (up to 374 million for NQ + ES, against 141 million for the prototype).
- Training (8 weeks): $111.17. Validation (2): $43.12. Final test (3): $71.72. Credits left, to check on the Billing page: $111.74.
- With all the weeks: $114.26 to pay after the credits, so above the personal budget of $100, before taxes. With the removal order (without 2025-05-11 and 2025-10-05): $89.63.
- The Sundays cost $1.05 in total: they are kept.
- **2026-11-01 is marked "degraded"**: the Databento tracker explains it by a missing Saturday and early Sunday session of channel 335 (FSPI sports indices). NQ and ES are not concerned, and the next Sundays have the same mark. Proposed: keep this week, although the rule says to replace it. To be approved by Alexandre.
- 2026-07-30 is now "available".
- Computed for the whole plan: about 190 GB with the derived files, and about 3 h 10 per pass of the medium model on the NQ training weeks (prototype included), so more than 30 h for 10 passes.
- **Open**: number of weeks, and when to buy. Proposed: training and validation first, once the code of several weeks is ready, final test only before phase 11.

### Decisions (approved by Alexandre, 2026-12-25)
- The 13 weeks are kept, bought in stages: training and validation once the code of several weeks is ready, final test only before phase 11. The exact price is approved again before each purchase.
- The week of 2026-11-01 is kept: its problem does not concern NQ or ES.
- Next step: code for several weeks, starting with the broken Sunday snapshots. Rules approved before the code.

## 2026-12-25: Several weeks, order of work, and step 1 (broken Sundays), rules fixed before the code

### Order (approved by Alexandre)
1. Broken Sundays. 2. Several weeks and contracts. 3. Download in stages. Then one single week is bought, 2026-01-11 ($14.12, inside the credits): it has a new contract and a broken Sunday. 4. Macro calendar. 5. Vocabulary version 2. 6. Labels and features on several weeks. 7. Large files. Then the rest of the training weeks and the validation weeks.
- Not now: summaries of the past, test of ES, new controls of the continual learning.

### Broken Sundays
1. **Weeks concerned**: Sunday 2025-12-07 or later, 7 weeks out of 13. The date is in a config.
2. **Start**: the book starts at the snapshot of Monday 00:00 UTC. Everything before is ignored by every step.
3. **Loss**: 1 hour of Sunday evening in winter, 2 hours in summer. Nothing changes from 09:30 to 16:00.
4. The other weeks keep their Sunday.
5. **Test**: the Sunday of the prototype week is removed. After Monday 00:00 UTC, the book must be identical to the one we have, order by order.

### `[GAP]` and `[ROLL]` are not used
- A sequence of the model never crosses two sessions, and the prices are relative. So the model never sees the jump between two contracts or two weeks. The two numbers stay in the vocabulary, not used, and a test protects this rule.

## 2026-12-25: Several weeks, step 1, broken Sundays, results

### Delivered
- `src/normalization/week_start.py`, `configs/known_data_problems.yaml`, `tests/test_week_start.py`. The cut is made at the normalization, so every later step ignores the Sunday. It depends only on the date of the file: nothing to remember by hand.
- The program stops if the first message of Monday 00:00 UTC is not a snapshot, if an event is cut in two, or if a Sunday that should be good has no snapshot flag.
- `event_index` stays the row number of the raw file.
- **Two later steps had to change**, because they supposed that the data starts at 18:00:
  - Shape of the day (`fit_profile`): the missing hours come from the other training sessions. Before, one missing hour made the whole shape empty.
  - Slow features: the age of the session is counted from the first message. Before, a window of 30 min could be computed on 5 min only, without any warning.
- 10 new tests in `tests/` (5 of them are one test with 5 sizes of blocks), 1 in `tests_torch/` (a sequence never crosses two sessions).

### Test on the real data: the prototype week without its Sunday (Linux, from the raw files)
- 680,102 rows ignored for NQ and 596,246 for ES. All the checks of the 5 sessions are OK.
- **Book of Monday: identical.** 20,288,822 (NQ) and 16,408,332 (ES) messages have the same place in the queue, and the 69 columns of the book states are equal: 0 difference.
- Merged stream: 38,267,072 rows, 0 problem.
- Features: no wrong value. Some are empty during the first 30 minutes, as at each start of a session.
- Labels, with the same shape of the day: same barriers and same labels from 30 minutes after the start. The first label is 10 minutes after the start.
- Tokens: no wrong value. For 9,418 messages out of 38 million, the age or the change of size of an order placed on Sunday has "no value", because we did not see its start. The book fields are empty for the 30 first messages.
- The files already on the disk do not change: the shape of the day of round 1 is found again exactly.

### Known limit
- The volume before Monday 00:00 UTC (1 or 2 hours of the 23 of the session) is lost for 7 weeks.

## 2026-12-25: Several weeks, step 2, one command per week

### Rules (approved by Alexandre before the code)
1. One list of weeks: `configs/weeks.yaml`. The code finds the contracts, the sessions and the folders.
2. One command per week, from the raw files to the tokens, that goes on after a stop.
3. The training can read sessions of several contracts.
4. Test: the prototype week built with the new command must give the same files.

### Delivered
- `scripts/run_week.py`, `src/pipeline/`, `src/calendars/weeks.py`, `configs/weeks.yaml`, `configs/pipeline.yaml`, `tests/test_week_run.py` (7 new tests).
- The work of the scripts `normalize_databento.py`, `build_book.py` and `merge_streams.py` is now in `src/` (`normalize_run.py`, `book_run.py`, `merge_run.py`). The old scripts and the new command use the same code.
- 6 stages: normalization and book of each market, merge, tokens. A complete stage is not done again. If its settings, its inputs or its files change, it is done again, with all the next ones.
- The run stops if a check fails, if a session is missing, or if files of another script would be replaced (`--overwrite` to accept).
- **A week of the final test is refused.** Nothing in the command line can open it.
- Training: `tokens_dir: data/tokens/CME/{contracts}/v2` finds the contract of each session. `training_weeks` gives the Sundays instead of the 45 sessions.

### Test on the real data
- Monday 2025-02-03, both markets, from the raw files (Linux): the 7 Parquet files have the same content, column by column. The tokens and their times are the same files, byte for byte.
- **The 5 days on the Mac** (`--output-root data/check`): the 50 files (messages, books, queues, merged stream, tokens) are the same as the old ones, byte for byte. The 5 reports too. 15 minutes for the week. 205 tests passed. **Step 2 is done.**
- Computed from this speed: about 4 h 15 for the 13 other weeks together, about 40 minutes for the largest one.

### Left for later
- Labels and features are not in the command yet: they need the shape of the day of the training weeks (step 6).
- The validation of a training is still one single day. How to use the 10 days of the validation weeks is to be decided before the training.
- The rows of the sessions in memory: about 6 GB for the 9 training weeks (computed: 761 million NQ messages x 8 bytes). To reduce at step 7.

## 2026-12-25: Several weeks, step 3, download in stages (nothing is bought)

### Rules (approved by Alexandre before the code)
1. Exact price first, then the script waits for "yes".
2. One week at a time, NQ and ES. A stop never pays twice.
3. Limit: the total cannot go above the credits ($125), except with `--use-personal-budget`, and never above $225.
4. A week of the final test is refused. No option can change it.
5. The days with a known problem are shown before the question.

### Delivered
- `scripts/download_week.py`, `src/ingestion/week_download.py`, `src/ingestion/spending.py`, `configs/budget.yaml`, `tests/test_week_download.py` (10 new tests), 1 new test for the estimate.
- **Money already spent** = the price of every batch job of the account, also those bought on the web site, and the files of the repo that the account does not price yet. Streaming is not counted. The Billing page stays the reference.
- **Double payment**: before a purchase, the script looks in the account for a job with exactly the same data. So even if the network is cut just after the purchase, before the id is saved, the job is found again.
- After each file, the billed price is compared with the price shown.
- `estimate_weeks.py` now reads the credits left, and the weeks still to buy, instead of numbers written by hand.

### Checks
- Tests with a fake Databento: "no" buys nothing, two kinds of network cut, a file without its line in the MANIFEST. In each case, 4 jobs are paid and not more.
- On the real MANIFEST, without network: $13.25 spent, the prototype week is complete, 13 weeks to buy.
- Checked in the official docs (2026-12-25): `list_jobs` gives only the id, the state and the date. The price and the data of a job are in `get_job_details`.
- **Not tested**: the real calls, because they need the key. The first real test is the week of 2026-01-11.

## 2026-12-25: First new week, 2026-01-11 (NQH6, ESH6), bought and built

- Bought by Alexandre with `download_week.py`: $14.12, billed exactly as shown. Total spent: $27.38. Credits left: about $97.62, to check on the Billing page.
- `run_week.py` on the Mac: 16.4 minutes, no failed check. Reports: `reports/weeks/2026-01-11/`.
- 90,224,268 NQ messages in the raw file, as in the estimate of Databento. 198,017 are before Monday 00:00 UTC and are ignored (109,725 for ES).
- **Book: 8 daily snapshots out of 8 are equal**, order by order, in queue order (Tuesday to Friday sessions, both markets). The snapshot of Monday is the start, so it cannot be compared.
- 0 unknown order, 0 FIFO error without explanation (3.55 million tests), 0 fill that does not fit the book. 115 FIFO errors after two icebergs in the same event: the known limit.
- Merged stream: 150,082,506 rows, 0 problem.
- **The Sunday was really broken** (separate code, raw files): none of the messages before Monday has the snapshot flag. Among the orders that are in the Sunday list and in the Monday snapshot at the same price, up to 10% of the neighbours in a queue are in the wrong order (14 of 144 for NQ, 489 of 5,100 for ES). A few of them can have lost their place normally between the two.
- So steps 1 to 3 work on a new contract, a new year and a broken Sunday.
- The tokens of this week use the vocabulary v1, fitted on February 2025. They are only a test: they are built again with version 2 (step 5).

## 2026-12-25: Several weeks, step 4, macro calendar, rules fixed before the code

### Rules (approved by Alexandre)
1. Three types only, as before: NFP, CPI and FOMC.
2. The real release date, not the planned one. Some releases were moved in autumn 2025 because of the US government shutdown, and the weeks of 2025-10-05 and 2025-11-30 are in this period.
3. Official sources only (BLS and Federal Reserve), with the link next to each date.
4. Protection: the code stops if a week is not marked as checked in the calendar, even if it has no release. Today, a missing week would give "nothing planned" without any warning.
5. Test on the data: in the week of 2026-01-11, the activity must jump at the minute of each release.

### Release days: not a separate strategy
- Question of Alexandre: why not trade only the release days? Reasons against it: the direction depends on a number that is not in the book, the NQ spread was 25 ticks at 8:30:00 and 147 ticks 4.5 s later (NFP of 2025-02-07), about 32 releases per year give an error of about 9 points on a hit rate, and too few examples to train.
- **Decision**: train on all the days, with the calendar as a feature. The rule of decision does not change (expected gain above the cost). The results are also shown apart for release days and normal days, as an exploratory analysis only.

## 2026-12-25: Several weeks, step 4, macro calendar, results

### Delivered
- `configs/calendars/macro_releases.yaml` (14 weeks), `src/calendars/macro_calendar.py`, `src/calendars/release_activity.py`, `src/calendars/release_report.py`, `scripts/check_macro_releases.py`, `tests/test_macro_calendar.py`. Net: 8 more tests.
- Report: `reports/weeks/2026-01-11/macro_releases.md`.

### The releases (read on the BLS and Federal Reserve sites on 2026-12-25, New York time)

| Week | Role | Release |
|---|---|---|
| 2025-02-02 | training | NFP, 02-07, 8:30 |
| 2025-05-11 | training | CPI, 05-13, 8:30 |
| 2026-01-11 | training | CPI, 01-13, 8:30 |
| 2026-03-01 | training | NFP, 03-06, 8:30 |
| 2026-06-07 | validation | CPI, 06-10, 8:30 |
| 2026-07-26 | final test | FOMC, 07-29, 14:00 |
| 2026-09-13 | final test | FOMC, 09-16, 14:00 |
| 2026-11-01 | final test | NFP, 11-06, 8:30 |

- The 6 other weeks have no major release: 2025-03-23, 2025-07-06, 2025-08-17, 2025-10-05, 2025-11-30, 2026-04-19.
- Shutdown of autumn 2025: the NFP planned on 2025-12-05 was published on 12-16, so the week of 2025-11-30 has none. The week of 2025-10-05 had none planned.
- FOMC = the statement after a meeting. The statement on longer-run goals of Friday 2025-08-22 and the minutes are not counted.

### Protection
- The code stops if the week of a session is not checked. It also stops for an unknown type (a typing mistake would hide a release), a source that is not the BLS or the Federal Reserve, or a release outside the checked weeks.

### Test on the data
- Rule, written by Claude before looking at the week: the minute of the release has at least 3 times the messages of a usual minute (median of the 30 minutes before), and it is the busiest minute from 30 minutes before to 30 minutes after.
- **CPI of 2026-01-13: good for both markets.** NQ: 65,809 messages against 3,566 (18.5 times). ES: 53,820 against 1,762 (30.5 times). The 4 other days at 8:30: 1.1 to 2.9 times.
- NFP of 2025-02-07: 26.1 times (NQ) and 26.6 times (ES). This jump was already known.
- Controls on 2026-01-13: 7:30, 8:29 and 8:31 are refused, and so is 8:30 on the next day.
- Separate code (no `src/`): same counts, with `ts_recv` and with `ts_event`.
- **Limits**: 9:30 passes on any normal day, because of the cash open. A smaller number can pass too (ES, 2025-02-05, 8:30: 4.1 times). So the test finds a wrong hour, but it does not replace the official source.

### The features of the prototype week do not change
- The two calendar columns are equal to the saved files on the 5 sessions. The complete file of 02-07 was built again: the 86 columns are equal.
- Linux check: 218 passed, 2 skipped, 4 failed because of an old scikit-learn (known). To run on the Mac: 224 tests expected.

### Problem found: no FOMC before the final test
- Training: 2 NFP and 2 CPI. Validation: 1 CPI. Final test: 2 FOMC and 1 NFP. The model will never learn from an FOMC, and we cannot see on the validation weeks how it behaves at 14:00 on such a day.
- The weeks are not changed: they were chosen by a rule, and moving them now would be a choice made after looking.
- **Decision (approved by Alexandre, 2026-12-25)**: the 14 weeks are kept. The main result keeps all the days, and the FOMC days are also shown apart. 4 releases in training are also too few to learn a separate behaviour for each type.
- For step 5: `[MACRO_EVENT]` must be decided again. The reason written before ("no such event in the training days") is not true any more with the 9 training weeks.

## 2026-12-25: Several weeks, step 5, vocabulary version 2, rules fixed before the code

### Seen with the tokens v1 (February 2025 against January 2026, no choice made on the price)
- The groups of v1 hold well. Messages that change group: 0.4 to 5.1% for the action, the side, the size and the times, 9 to 11% for the distance, 16% for the NQ spread, 17 to 22% for the best sizes.
- One weak point: for ES, 5.8% of the messages have more than 50 orders ahead (3.8% in February), all in one group.
- So version 2 is a small correction. No gain on the price is expected from it.

### Rules (approved by Alexandre)
1. The 9 training weeks only. Never the validation or the final test.
2. Same weight for each week. If not, the active weeks of 2026 decide almost alone.
3. Same fields and same limit of 0.1%. New candidate bounds only where the last group is above 1%: 75 and 150 orders ahead (100 was already there).
4. No `[MACRO_EVENT]`: 4 releases in the training are too few to learn it. The calendar stays a feature given at the decision.
5. Two times. Now: the code, and a draft (`v2_draft`) on the 2 weeks that we have. The real `v2` is computed once, when the 9 weeks are here. No long training before.
6. Tests: v1 is found again exactly with its two days, and a separate code gives the same groups.

### Limit, for the thesis
- With bounds computed on the 9 weeks, a continual learning experiment knows a little about weeks that the model has not seen yet. Proposed for phase 10: a vocabulary computed only on the weeks of the first training. To be decided then.

## 2026-12-25: Several weeks, step 5, vocabulary version 2, code and first draft

### Delivered
- `scripts/fit_vocabulary.py`, `src/pipeline/vocabulary_fit.py`, `src/tokenizer/vocabulary_report.py`, `configs/tokenizer/nq_es_v2.yaml`, `tests/test_vocabulary_weeks.py` (6 new tests). `VocabularyBuilder` can now give the same weight to each week.
- Without `--draft`, the script stops if one of the 9 training weeks is missing. The validation and the final test are never listed.

### Checks
- **v1 is found again exactly**, with its two days (24 seconds, 2.8 GB of memory).
- Separate code (no `src/`), from the merged files of the 2 weeks: same bounds for the new distance, the size, the orders ahead and the two times. The other fields are not checked again with separate code: their raw values were checked in phase 7.
- Linux check: 224 passed, 2 skipped, 4 failed because of an old scikit-learn (known). 230 tests expected on the Mac.
- Draft on 2 weeks: 106 seconds. Computed for 9 weeks: about 8 to 10 minutes.

### Problem found with the approved rule: the mean of the weeks removes rare groups that mean something
- The calm week divides the rare groups of the volatile week by almost two, and they fall below 0.1%.

| Lost by the draft | February 2025 | January 2026 |
|---|---|---|
| Order moved to a price better than the best one | 0.13% | 0.06% |
| NQ, mid move of 1.5 ticks or more, up or down | 0.30% | 0.06% |
| Strong imbalance of the book, more than 0.7 | 0.22% | 0.07% |

- These are the messages of the fast moments. The first one is the clearest: it would share its number with an order moved to the best price.
- **Rule changed (choice left to Claude by Alexandre, 2026-12-25). It replaces rule 2**: a group is kept if it has at least 0.1% of the messages in at least one training week. On the 2 weeks, this keeps all the bounds of v1 except one (for NQ, a mid move of 1.5 ticks and one of 2 ticks or more share a group), and adds 75 orders ahead. It was found by looking at the frequencies of the groups only, never at the price.
- Risk: a group can exist because of one special week only. Accepted: at 0.1% of a week, it has tens of thousands of examples.

### Draft with the new rule (`v2_draft`, 2 weeks)
- Against v1: one new bound (ES, 75 orders ahead), and the bounds of 2 ticks of the NQ mid move are removed. Nothing else changes. Report: `reports/vocabulary_v2_draft.md`.
- v1 is still found again exactly. Separate code: same bounds for the same 5 fields.
- Session of 2026-01-12 encoded with the draft, in memory: only the orders ahead and the mid move differ from the tokens v1.
- Linux check: 225 passed, 2 skipped, 4 failed because of an old scikit-learn (known). 231 tests expected on the Mac.
- **Step 5 is done, except the last computation**: the real `v2` is computed once, when the 9 training weeks are here (step 8). A draft is never used for a real training.
- Run on the Mac (2026-12-25): 231 tests passed, draft in 77 seconds.

## 2026-12-25: Several weeks, step 6, labels and features, rules fixed before the code

### Rules (approved by Alexandre)
1. **Features**: a new stage of `run_week.py`. They do not use the shape of the day, so they are final at once.
2. **Shape of the day**: same method, the median of the training days, so one NFP does not make a habit. Never the validation or the final test.
3. **Labels**: a separate command, because they need the 9 training weeks. A draft now, the real version after the purchase.
4. A new folder for these labels. Those of phases 5 to 9 are not replaced.
5. Same settings: width 0.75 for the tests, same horizons, NQ as the target of the features.
6. Tests: the features and the labels of the prototype week are found again exactly, no value reads the future, and a separate code gives the same values.

## 2026-12-25: Several weeks, step 6, labels and features, results

### Delivered
- Features: a new stage of `run_week.py`. File: `data/interim/CME/<NQ contract>/features/`. The calendar is read before any work, so a week that nobody checked stops at once. A correction of the calendar makes the features of this week again. The run stops if a feature is empty more than 1% of the time from 09:30 to 16:00.
- Labels: `scripts/build_week_labels.py`, `configs/labels/weeks_v2.yaml`, `src/pipeline/week_labels.py`, `src/labels/day_shape.py`, `src/labels/week_label_report.py`. Files: `data/interim/CME/<contract>/labels_v2/` (`labels_v2_draft/` for a draft). The shape of the day is in `configs/labels/day_shape_<version>.json`.
- Without `--draft`, the script stops if one of the 9 training weeks is missing. The validation weeks are labelled with the shape of the training weeks. The final test is never listed.
- A training config can read several contracts: `data/interim/CME/{NQ}/features`. The folder of the state vectors does not do it yet (step 9).
- `src/pipeline/week_choice.py` chooses the weeks, for the vocabulary and for the labels. 8 more tests.

### Checks on the real data (Linux)
- **Prototype week found again exactly**: the 86 columns of the features on the 5 sessions, and all the labels of NQ and ES (9.8 million rows), with the shape of its 3 days.
- **No look at the future, week of 2026-01-11.** Features: the files of 01-13 were cut 2.3 s after the CPI, and the 52,203 rows before the cut are the same. Labels: all the prices of 01-14 after 10:00 were changed, and no barrier and no finished label changed before 10:00, for both markets.
- **Separate code** (no `src/`): same shape of the day for both markets, and 6,000 random labels of January without any difference (barrier, label, exit time, move and spread). The features are not checked again with separate code: the code did not change since phase 6.
- Time: 27 seconds for the features of a week, 21 seconds for the labels of 2 weeks.
- Tests: 233 passed, 2 skipped, 4 failed because of an old scikit-learn (known). The 45 PyTorch tests pass. 239 tests expected on the Mac.

### Seen in the data: does a shape of February 2025 work in January 2026?
- Shape of the 3 days of the prototype, never fitted on January. Ratio = real move / expected move at 1 min. 1 is right.

| | NQ, no shape | NQ, with shape | ES, no shape | ES, with shape |
|---|---|---|---|---|
| 08:30-09:30 | 1.68 | 2.08 | 2.00 | 2.82 |
| 09:30-10:30 | 1.27 | 1.00 | 1.25 | 0.99 |
| 10:30-16:00 | 1.00 | 1.03 | 1.02 | 1.07 |
| 16:00-17:00 | 1.50 | 1.87 | 1.49 | 2.09 |

- **The shape of the open is stable**: 11 months later, it still gives the right size at 09:30-10:30.
- **It is wrong at 08:30-09:30 and after 16:00.** The week has a CPI at 8:30, and the shape does not know the releases. After 16:00, the cause was not searched. The main tests are at 09:30-16:00.
- Labels of the two weeks, NQ, 1 min, width 0.75, whole session: 37 / 36 / 27% and 38 / 37 / 25% (up / down / neither). So the width of 0.75 gives the same balance on the two weeks.

### Known limit, kept as in phase 5
- The first move after 18:00 starts from the last price before the open. So the first 15 minutes contain the jump of the open: 1.99 instead of 0.63 for NQ, 1.54 instead of 0.75 for ES. It can only change the barriers of the first part of the evening. Not corrected: the approved rule is the same method, and the main tests are far from it.
- US and European clocks change on different dates: in the week of 2025-03-23, London opens at 4:00 in New York and not at 3:00. The shape of the other weeks is a little wrong there.

### Left for step 8
- Real `v2` of the vocabulary and of the labels, computed once, when the 9 training weeks are here. A draft is never used for a real training.
- Run on the Mac (2026-12-25): the 6 first stages were not done again, features in 17 seconds, labels of the 2 weeks in 15 seconds.

## 2026-12-25: Several weeks, step 7, large files, rules fixed before the code

### The problem
- NQ alone is read inside the merged files, with the row of each NQ message in memory: 761 million rows x 8 bytes = 6.1 GB for the 9 training weeks.
- One pass on the 9 weeks is about 46,400 steps and 3 h 10 (computed from the measured speed). The models of phase 8 had 22,020 and 29,930 steps in 10 passes.

### Rules (approved by Alexandre)
1. **Marks instead of the complete list of rows**: one row kept every 1,024 messages, about 6 MB. The blocks must be exactly the same.
2. **2 passes at most** for the first model, about 6 h 30. Then the same model, same seed, with 4 passes, about 13 h. **4 passes are kept only if they win at least 0.05 bit** on the 10 validation days. The choice is then used for all the models, NQ + ES too. If the loss still falls clearly at the end of the chosen training, it is discussed before the other ones.
3. **One save every 1,000 steps**, about 4 minutes. Before: every half pass.
4. **Control on the 10 validation days during the training**: a fixed sample of 400 blocks per day, same weight for each day, 8 times per pass. At the end, the 10 days are measured completely.
5. **Fine-tuning and regressions: one decision every 5 seconds** for the training. The validation and the test keep all the decisions. The baseline follows the same rule.
6. **Tests**: a small training gives exactly the same weights as the old code, also after a stop. The memory is measured on the 2 weeks.

### Limits known before
- The validation days choose the stop, the number of passes and the settings. Their result will be a little too good. Only the final test is honest.
- Test of ES: about 80 hours for 3 seeds of each version with 2 passes. To be decided after the first model.
- A better loss on the next message is not a better prediction of the price (phase 9).

## 2026-12-25: Several weeks, step 7, large files, results

### Delivered
- Marks: `src/training/stream_rows.py`. Used by the pre-training, the validation, the fine-tuning and phase 10.
- Long training: `src/training/validation_sample.py` (fixed sample of the validation days), `src/training/complete_validation.py` (every message of the 10 days at the end, one file per day), and saves in the middle in `src/training/pretraining_run.py`.
- Configs: `configs/training/weeks_nq_2passes.yaml` and `weeks_nq_4passes.yaml` (they differ only by the passes), and `weeks_check.yaml` (technical check on the Mac). Report: `scripts/report_week_pretraining.py`, with the choice of the number of passes.
- The fine-tuning reads the messages in the file when it needs them. Before, all the training days were in memory, normal and mirrored: about 24 GB for 9 weeks (computed).
- One training decision every 5 seconds: setting `seconds_between_training_decisions` for the regressions, LightGBM and the state vectors. Without it, everything is as in phases 6 and 9. The fine-tuning already did it.
- 20 new tests in `tests/`, 5 in `tests_torch/`.

### Checks on real data
- **Memory**, NQ on the 10 days of the 2 weeks: 1,353 MB for the complete list, 1.3 MB for the marks. 20,000 random blocks: 0 different.
- **Same training as the old code** (Linux, CPU, small model, pieces of 1 million messages of 4 real days): exactly the same weights, the same losses and the same tables.
- **Stopped with a kill** in the middle of a pass, then started again from the last save: exactly the same weights.
- Fine-tuning: the messages read in the file are equal to those of the old code, normal and mirrored, for NQ and for NQ + ES.
- Sample against the complete measure, 100 blocks per day, model almost not trained: 10.94 against 10.92 bits. So the sample is for the controls only. The choices of the journal use the complete measure.
- Linux: 253 tests passed, 4 failed because of an old scikit-learn (known), and the 50 PyTorch tests pass. 259 tests expected on the Mac.
- **Technical check on the Mac** (2026-12-25, `weeks_check.yaml`, 1 pass on 02-03): 259 tests passed. 1,323 steps, about 6 minutes, about 66,000 messages per second, as in phase 8 (66,066). The complete measure takes 95 seconds for 33 million messages. The training loss and the validation loss fall together. These losses are not a result.
- So, for the 9 weeks (computed): about 6 h 40 with 2 passes and 13 h 05 with 4 passes, controls and complete measure included.

### Details decided while coding
- The sample uses only the blocks that count half a context, so each day has exactly the same weight. The first 2,048 messages and the last ones of a day are never in it.
- The two trainings have no early stop: with 2 or 4 passes, a stop would make the comparison unclear.

### Left for step 9
- For the price, the training still validates on one single day, and the rounds are written by hand. The rules for the 10 days are to be decided before the first result.
- The folder of the state vectors does not follow the contracts yet.

## 2026-12-25: Several weeks, step 8, money and order of the purchases (nothing is bought yet)

### Decision (Alexandre)
- **The 9 training weeks are kept**, although the plan goes above the first personal budget of $100. No week is removed.
- Spent: $27.38. Left to buy: training $97.05 (7 weeks), validation $43.12 (2), final test $71.72 (3). Total of the plan: $239.27, so $114.27 above the credits, taxes not included.
- `configs/budget.yaml`: personal budget $115, so $240 in total. This is the price of the plan and nothing more. Each purchase still waits for "yes".

### Order
1. The 7 training weeks. They fit in the credits, with only $0.57 left: $124.43 of $125.
2. `run_week.py <Sunday> --no-tokens` on each one, then the check of the macro releases.
3. The real `v2` of the vocabulary and of the labels, then the tokens v2 of all the weeks.
4. The 2 validation weeks, with the personal budget.
5. The final test only before phase 11.

- `--no-tokens` is new: without it, the tokens of each new week would be written with v1, then again with v2. 1 more test.

## 2026-12-25: Several weeks, step 8, week of 2025-03-23 (NQM5, ESM5), bought and built

- Bought by Alexandre: $13.59, as shown. Total spent: $40.97. Credits left: about $84.03.
- `run_week.py --no-tokens` on the Mac: 15.1 minutes, no failed check. Reports: `reports/weeks/2025-03-23/`.
- 84,235,610 NQ messages and 60,568,601 ES messages in the raw files, as in the estimate.
- **Book: 10 daily snapshots out of 10 are equal**, order by order, in queue order. This week has a good Sunday, so the Monday snapshot is compared too.
- 0 unknown order, 0 FIFO error without explanation (3.78 million tests), 0 fill that does not fit the book. 419 FIFO errors after two icebergs in the same event: the known limit.
- Merged stream: 144,733,425 rows, 0 problem.
- **Separate code** (no `src/`): the first 3.0 million NQ messages and 2.6 million ES messages of Monday are equal to the raw files, and a plain replay gives the same 10 levels on each side for 600 random book states of each market. Control: with one cancel out of 1,000 forgotten on purpose, the check sees it. 26,000 values of 13 features on the 5 days: same values (rounding of the file).
- The days start at 18:00 New York in summer time too (22:00 UTC).
- London opens at 4:00 in New York this week, not at 3:00: the messages double at 4:00. This was expected (US and European clocks).
- So the code works on a June contract, in summer time, with a good Sunday. The 6 other training weeks can be bought.

## 2026-12-25: Correction of the credits left

- **The Billing page shows $41.55 of credits left, not $84.03.** Alexandre had already spent about $42.50 on this account before the project. The script counts only the batch jobs of the account and the files of the repo, so it could not see this money. Every "credits left" written before in this journal is about $42.50 too high.
- `configs/budget.yaml`: the credits of the project are now $82.52 (41.55 left + 40.97 spent).
- Left to pay after the credits, taxes not included: $41.91 for the 6 training weeks, $43.12 for the validation, $71.72 for the final test. **Total: $156.75, and not $114.27.**
- **Decision (Alexandre, 2026-12-25): all the weeks are kept, and he pays the difference.** The other choice was to remove 2025-05-11 and 2025-10-05 ($132.12).
- The personal limit of the script is now $158, so $240.52 for the whole project. Each purchase still waits for "yes".
- Databento (docs read on 2026-12-25): the credits are used first, then the card of the account is billed for the month. The documentation does not mention a way to buy credits in advance. A monthly limit can be set on the Billing page.

## 2026-12-25: Several weeks, step 8, the 6 other training weeks are bought

- 2025-05-11, 2025-07-06, 2025-08-17, 2025-10-05, 2025-11-30 and 2026-03-01: $83.46, billed as shown. **The 9 training weeks are on the disk.**
- Total spent by the project: $124.42. To pay after the credits: $41.90, taxes not included.
- The 24 new files have the size and the sha256 of the MANIFEST. They are not built yet.
- Left to buy: validation $43.12, final test $71.72.

### Week of 2025-05-11 built, then a false alarm on the week of 2025-07-06
- 2025-05-11: 12.6 minutes, no failed check, **10 snapshots out of 10 are equal**, 0 FIFO error without explanation. CPI of 2025-05-13: 21.2 times the usual minute for NQ, 15.0 for ES. Good.
- On 2025-05-15 at 8:30, the activity also jumps (10.6 and 8.2 times), without any NFP, CPI or FOMC. The calendar has only three types, by decision, so the features do not know this jump.
- 2025-07-06 stopped at the normalization of ES: "duplicates: 1" on 2025-07-09.
- **It was not a duplicate.** At 10:00:00 New York, an iceberg was filled and reloaded twice in the same packet, by two different aggressors. The two `M` are exactly the same (time, sequence, price, size), but there is a fill of this order between them.
- **The check was wrong, not the data.** Now, two equal messages are a copy only if the order is not filled between them. A true copy is still found (tested). 1 more test: 261 expected on the Mac.
- The normalization alone was run with the corrected check on ES of 2025-07-06 and on both markets of the 4 weeks after it (Linux): no problem on any day. In the week of 2026-03-01, the messages of the broken Sunday are ignored: 706,595 for NQ and 382,999 for ES.
- The check looks at one block of the file at a time. The weeks already built had 0 duplicate with the old check, which was stricter, so they do not change.

### Second stop of the week of 2025-07-06: the snapshot was wrong, not the book
- The ES book stopped: "snapshot with 1 different levels", snapshot of 2025-07-07 20:00 New York. One bid level out of 1,392 (6,265.00). Same 17 orders, same sizes, but one order of 1 contract was first in the snapshot and 5th in our book.
- This order is an iceberg. At 19:25:04 it was filled for 1 and reloaded at 1. The size shown does not grow, so the snapshot left it at its old place. We send it to the back.
- **The market says who is right.** At 20:06:28 three sell orders of the same event took this level, one after the other. The last one filled our iceberg, after the 3 orders that the snapshot puts behind it.
- Separate code, ES session 2025-07-08 after the snapshot (7.7 million messages, 1,958 reloads at the same size): 1,484 FIFO errors with the rule of the snapshot, 18 with ours (known limit of the double reloads).
- New rule of the check: a level is counted apart ("Old place" in the report) only if the orders and the sizes are the same, and if the queues are equal without the icebergs reloaded at the same size. Everything else still stops the program. 2 more tests: 263 expected on the Mac.
- For these levels the replay now keeps our queue. Before, the book took the wrong queue of the snapshot. The weeks already built had no different level, so they do not change.
- To avoid a new stop, the books of the next weeks were replayed in advance with the real code (Linux, nothing written in the repo): ES of 2025-07-06, and both markets of 2025-08-17, 2025-10-05, 2025-11-30 and 2026-03-01. 45 sessions, no failed check. The same case appears once in 2 other weeks of ES (snapshots at the start of the sessions 2025-08-19 and 2025-10-08), never for NQ.

## 2026-12-26: Several weeks, step 8, the 9 training weeks are built

- Run on the Mac: 2025-07-06 (end), 2025-08-17, 2025-10-05, 2025-11-30 and 2026-03-01 in about 74 minutes. No failed check.
- Books of these 5 weeks: 48 daily snapshots compared, 0 real difference, 3 levels with an old place (ES, one in each of 3 snapshots). 0 FIFO error without explanation in 18.4 million tests. 1,046 errors after two icebergs in the same event: the known limit.
- NFP of 2026-03-06 at 8:30: 6.8 times the usual minute for NQ, 8.8 for ES. Good for both markets. The jump is smaller than in 2025 mostly because the usual minute has many more messages.
- **Separate code** (no `src/`):
  - Merged files of 6 weeks (30 sessions, 887,488,669 rows): exactly the NQ and ES messages, and the time never goes back. 82,800 different seconds of features in each session.
  - Plain replay of the first million messages of a Monday, NQ and ES, for the 6 weeks (NQ of 2025-07-06 not done): 5,500 book states and about 96,000 places in the queue, 0 difference.
  - Session of 2025-07-08 of ES, with the wrong queue of the snapshot on purpose: only the level of the iceberg is different. So the files do keep our queue.
- The first version of this control gave 45% of differences: it did not count the queue in front of a new order. The mistake was in the control, not in the files.
- The 9 training weeks have 1,323,403,582 messages in the merged files.
- `configs/pipeline.yaml` now uses the vocabulary `v2`. It must be computed before any new token.
- The prototype week was built by the old scripts. To write its tokens `v2`, it is built again with `run_week.py 2025-02-02 --overwrite`. The new command gave the same files, byte for byte (step 2), before the correction of the snapshots, which changes nothing for this week (0 different level).

### Separate checks, before the real `v2` exists
- The prototype week was started again before the real vocabulary was computed. The run stopped at the tokens, because `vocabulary_v2.json` is missing. Nothing is lost: normalization, books and merge are complete.
- **The rebuilt files of the prototype week are the same as the old ones** (sha256): the 10 files of book states, the 5 merged files, and 8 files of queue positions out of 10. The 2 other ones (NQ, 02-03 and 02-04) were replaced before their sha256 was read, but the merged files contain their values and are equal. The features are not rebuilt yet.
- **Vocabulary** (separate code, no `src/`): the raw values of the 45 sessions are counted again, 1,323,403,582 messages. The same code finds v1 and `v2_draft` again, 19 tables out of 19 each.
- Expected content of `v2`, written before the real file. Against v1: NQ size, new bound 7. Time since the last message, new bound 0.5 s. Time since the last message of the same market, new bound 1 s. Orders ahead, new bounds 15 (NQ) and 75 (ES). NQ mid move: the bounds of 2 ticks are removed. The 13 other tables do not change.
- **Shape of the day** (separate code): the draft is found again exactly, for both markets. The shape of the 9 weeks is computed too, to be compared with the real one.
- Linux check: 257 passed, 2 skipped, 4 failed because of an old scikit-learn (known). 263 tests expected on the Mac.

## 2026-12-26: Several weeks, step 8, real `v2` of the vocabulary, the labels and the tokens

- Run on the Mac: vocabulary 346 seconds, labels 71 seconds, tokens about 7 minutes for the 9 weeks (33 GB). 1,323,403,627 tokens, 45 of them are `[SESSION_START]`.

### Checks with separate code (no `src/`)
- **Vocabulary**: 19 tables out of 19 are equal, on the 9 training weeks and their 45 sessions only. The real file is also the one written in this journal before it existed.
- **Tokens: 0 difference.** The 18 fields of every message of the 45 sessions are computed again from the merged files and the book states, then compared with the token files. The times are equal too.
- **Shape of the day**: equal for both markets. **Labels**: 13,500 random labels (150 per market and session) without any difference: barrier, label, exit time, move and spread.
- **Prototype week**: the 5 files of features built again are the same as the old ones (sha256), like the books and the merged files. So the inputs of phases 6 to 10 did not change.
- The first version of the control of the tokens gave 144 differences in one session. The mistake was in the control: the code for "no value" became 0 in a column of 32 bits, before the first book.

### Seen in the labels
- NQ, 1 min, width 0.75, whole session: between 23% and 27% of "neither" in each of the 9 weeks. The balance of the labels is stable. Break-even at 10:30-16:00: 58.0% at 1 min, 69.5% at 10 s.
- With the shape of the day, the expected move is right in the training weeks (1.02 at 09:30-10:30, 1.01 at 10:30-16:00 for NQ). These weeks fitted the shape, so the honest check is on the validation weeks.
- **From 16:00 to 17:00 the shape makes it worse**: 1.32 with it, 1.06 without it (NQ). The cause was not searched. The main tests end at 16:00.

### Correction of `run_week.py`
- The run now stops before any work if the vocabulary is missing. Before, it stopped after 15 minutes. 1 more test: 264 expected on the Mac.

## 2026-12-26: Several weeks, step 8, the 2 validation weeks are bought and built

- 2026-04-19 and 2026-06-07 (NQM6, ESM6), approved by Alexandre: $43.12, the price shown. Total spent by the project: $167.54. To pay after the credits: $85.02, taxes not included. Left to buy: the final test, $71.72, only before phase 11.
- `run_week.py` on the Mac: 19.4 and 30.3 minutes, no failed check. 271,466,123 NQ messages and 184,046,032 ES messages in the merged files.
- **Books: 16 daily snapshots out of 16 are equal**, order by order. 0 FIFO error without explanation in 8.2 million tests. 402 errors after two icebergs in the same event: the known limit.
- **CPI of 2026-06-10 at 8:30**: 9.3 times the usual minute for NQ, 7.5 for ES. Good for both markets.
- On 2026-06-11 at 8:30, the activity also jumps (6.4 and 6.1 times), without any NFP, CPI or FOMC. The features do not know this jump, by decision (three types only).

### Checks with separate code (no `src/`)
- Start of each week, from the raw files: none of the messages before Monday 00:00 UTC has the snapshot flag, so the Sunday was really broken. The first messages of Monday (191,000 to 615,000 per file) are equal to the raw files.
- Plain replay of these messages: 6,000 book states with their 10 levels, and 80,000 places in the queue, 0 difference.
- **Tokens: 0 difference** on the 18 fields of the 455,512,155 messages, and on the times.
- **Labels**: 6,000 random labels, 0 difference. The files use exactly the shape of the day of the 9 training weeks, which did not change.

### Honest check of the shape of the day (weeks that did not fit it)
- Real move / expected move at 1 min, NQ: 1.05 at 09:30-10:30 (1.28 without the shape), 1.03 at 10:30-16:00 (1.01 without). ES: 1.01 and 1.05. So the barriers have the right size in the main tests.
- From 16:00 to 17:00: 1.15 with the shape, 0.86 without it (NQ).

### Before the long training
- The configs with 2 and 4 passes find their 45 training sessions and their 10 validation sessions, with the vocabulary `v2`. No session is in both.
- `check_memory.py` could not read a config with weeks. Corrected.
- Order: check by heart (about 1 minute), 2 passes, then 4 passes. The rule of the choice does not change: 4 passes only if they win at least 0.05 bit on the 10 days.

## 2026-12-26: Goal of the project, and new ideas for phases 9 and 10 (no result, no code yet)

### Goal, in the words of Alexandre
- A large pre-training, then continual learning, so that the model learns on the same day what the algorithms of the large institutions do. Then predict a sequence like an LLM, turn it into probabilities of the price move, and trade above a threshold.
- Not proven: that these habits last long enough, that they predict the price, and that the gain is above the costs.

### Approved by Alexandre
1. **The same-day learning test comes first**, before the fine-tuning. Its detailed rules are to be approved before the code.
2. **Write the future like an LLM, one word = one price step.** The transformer still reads every message. A step = a quarter of the barrier, up or down, with the time it took. Four steps more on one side = barrier touched. Many futures are drawn, then counted. Only this kind of word is tested: not one word per message, not one word per second.

- Why not one word per message: 10 s at the open is about 8,900 messages, and small errors add up. Why not one second: it is a human clock.
- About 16 steps to touch a barrier, computed for a random walk. To be measured.

### Measured: how much past the model sees (NQ, 9 training weeks, medians)

| | 09:30-10:30 | 10:30-16:00 |
|---|---|---|
| Past covered by 2048 messages | 2.4 s | 5.0 s |
| Messages in 10 s | 8,865 | 4,116 |
| Messages in 15 s | 13,354 | 6,210 |
| Past covered with the 240 summaries | 47 s | 101 s |

- At 09:30-10:30, 2048 messages cover 10 s in only 0.1% of the decisions. The summaries cover 15 s in 99.9% of them.
- Alexandre thinks that 10 to 15 s of past are the minimum to predict 10 s. Plausible, not proven.

### Same-day learning test (proposed, details to be approved)
- On the 10 validation days, the model is updated every 30 min and measured on the next 30 min, in bits per message. Frozen: no update. Today: the messages of the day already past. Control: the same amount, from another day at the same hours. **The answer is today against control.**
- The control day must be new for the model too. If it comes from the 9 training weeks, "today" can win only because its messages were never seen: this was the open question of the prototype week.
- The settings cannot be chosen and measured on the same days. Proposed: chosen on the week of 2026-04-19, measured on the week of 2026-06-07.
- Computed: about 1 h of learning per version and per pass over the 271 million NQ messages of the 10 days.

### Phase 9 (proposed, to be approved)
- Split: learn on the first 8 training weeks, choose the settings on the 9th (2026-03-01), measure on the 2 validation weeks. Success rule unchanged, and "each round" becomes "each of the 2 weeks".
- Known limit: the pre-trained model has already read the messages of the 9th week.
- Order: (1) logistic and LightGBM with more past, with a new version "2048 messages + 10 s". (2) Probing, with a curve of the direction at short horizons, exploratory. (3) Fine-tuning with and without the summaries: the summaries must learn on the price, so they cannot be tested before the fine-tuning. Direct answer against price steps. (4) 2 more seeds and a placebo if a model succeeds. (5) ES, to be decided later.
- The threshold is on the expected gain after costs, not on a fixed 60%. With 60% won, 40% lost at the same distance and a cost of 3.8 ticks, the gain is 0 at 19 ticks. The probabilities must also be checked: 60% must happen about 60 times out of 100.
- Fine-tuning: with one decision every 5 s and the mirror rows, one pass would take about 11 h (computed). One decision every 20 s is proposed: about 3 h.

### State at 18:00
- The training with 2 passes is running on the Mac since 17:20. The one with 4 passes starts just after it.

## 2026-12-27: Phase 8 on the 9 training weeks, results, and choice of the number of passes

- Run on the Mac, NQ alone, medium model, seed 1: 92,755 steps (about 6 h 35) and 185,509 steps (about 13 h 05). Report: `reports/pretraining_weeks_nq.md`.

| Mean of the 10 validation days, bits per message | 2 passes | 4 passes | Gain |
|---|---|---|---|
| Every message | 6.205 | 6.160 | 0.045 |
| First message of each event | 6.586 | 6.538 | 0.048 |

- **2 passes are kept**, for all the models. 4 passes win 0.045 bit, and 0.05 were needed. The rule is not changed after the result.
- The gain is real: 4 passes are better on the 10 days, by 0.029 to 0.061 bit.
- The loss does not fall any more at the end of the 2 passes (6.201, then 6.201 on the sample). The learning rate is almost at its lowest there, so this does not say that the model has learned everything.
- **Separate code** (numpy, no `src/`, no PyTorch, float32), 40 random sequences per validation day: 6.219 and 6.176 bits, gain 0.042. No day is more than 1.5 standard errors away from the complete measure.

### The model loses a lot on new weeks (exploratory, seen after the result, model with 2 passes)
- Simple reference = counts of the previous message, chained, fitted on one day and measured on the next day of the same week (Tuesday to Wednesday, Wednesday to Thursday). It shows how difficult a week is. It is weaker than the reference of phase 8, and it is not measured on exactly the same messages as the transformer.

| Bits per message | Transformer | Simple reference | Difference |
|---|---|---|---|
| 9 training weeks, mean | 5.60 | 8.05 | 2.44 |
| of which 2026-03-01 | 5.58 | 7.83 | 2.25 |
| 2026-04-19 | 6.11 | 8.22 | 2.11 |
| 2026-06-07 | 6.33 | 8.03 | 1.70 |

- April is partly more difficult. June is not more difficult than the training weeks for the simple reference.
- Learning by heart is probably not the main reason: during the first pass, on messages never read before, the training loss was already 0.54 bit below the validation loss.
- Probable reason, not proven: the habits of the trading programs change from week to week. On the prototype week, where the validation day followed the training days, this gap did not exist (5.984 and 5.986).
- Limits: two new weeks do not prove that the loss grows with the age of the model. Nothing here is about the price.

### Price steps measured on the 9 training weeks (NQ, 09:30-16:00, exploratory, no model)
- One step = a quarter of the barrier, width 0.75. Decisions without overlap at 10 s and 1 min.
- **The steps give back the label of the files: 122,848 decisions, 0 difference.**
- About 11 steps per decision at 10 s and 12 at 1 min (means), and not 16: the horizon stops many paths before.
- At 10 s, closes of 1 second give a wrong label in 16 to 17% of the decisions. Largest distance to the real price: 22 to 23% of the barrier with the steps, 73% with the closes.
- At 10 s, 10:30-16:00, the step is smaller than the spread in 43% of the decisions (6% at 09:30-10:30).
- **Trap: a step has the direction of the previous one in 52.6% of the cases at 10 s, but this is not a signal.** The price often goes a little past the line of a step, and this alone gives 53.2%.
- Computed for independent steps: 51% per step gives 54% on the barrier, and 52.5% gives 60%. So a small error per step becomes a large one.

### Proposed, not approved yet
1. Price steps: add how far the price went past the line to each word (direction, time, overshoot).
2. Price steps: add the answer "not finished before the horizon".
3. Price steps: compare each step with chance corrected for the overshoot, and not with 50%.
4. Price steps: first check that a model without information gives back the frequencies of the labels.
5. Same-day learning test: the control day is the day before, same hours, same number of messages. Monday is lost, so 4 days in April for the settings and 4 days in June for the measure.

## 2026-12-27: Same-day learning test, rules fixed before any code and any result

### Approved by Alexandre
- The 5 points above ("Proposed, not approved yet") are approved: the 4 points on the price steps, and the day before as the control.
- **Question**: does the model predict the next messages better if it has just learned the messages of the same day?

1. **Three versions.** Frozen: no learning. Today: the slots of 30 min of the day that are over. Yesterday (control): the same slots, but of the day before. Today and yesterday have the same number of blocks to learn in each slot.
2. **Start**: each day starts again from the model with 2 passes (`nq_2passes`). It learns every 30 min since 18:00. It is measured from 09:30 to 16:00: 13 slots per day.
3. **Settings**: learning rate 0.0001 or 0.0003, 1 or 2 passes on each slot. Each version chooses its own on the week of 2026-04-19, Tuesday to Friday.
4. **Measure**: week of 2026-06-07, Tuesday to Friday, nothing changed.
5. **Success**: today is better than yesterday by at least 0.01 bit, the interval excludes 0, and the gain is above 0 on each of the 4 days.
6. **Two more versions, idea of Alexandre: keep what the days before have taught.** Nightly: the model keeps Monday, then Tuesday, and does not change during the day. Continuous: the same, and it also learns every 30 min. Week of June only, with the setting chosen for today, no try of their own.
   - Nightly against frozen: does the recent past help? Continuous against nightly: does the same day still add something?
- Mixing old messages (replay) comes later: one change at a time.
- Not measured by this test: the price. 4 days are a good sign at most, not a proof.

### Details decided by Claude before any result
- Nightly and continuous come from one single training: the weights at the start of a day are the same. So their only difference is the same day.
- A new optimizer at the start of a run. Warm-up of 100 steps, then a learning rate that does not change. 8 sequences per step, weight decay 0.01, gradients limited to 1, bfloat16, one seed.
- Each version keeps its lowest loss, without the rule of the cheapest setting: 0.005 bit would be too large next to a success limit of 0.01.
- All the losses are means over the messages, so an active day weighs more. The gain of each day is shown too.
- Today and yesterday can keep another number of passes. Then they learn the same amount of messages, but do not read them the same number of times.
- Monday starts at 20:00 New York in these two weeks (broken Sundays): on Tuesday, today and yesterday learn nothing before 20:00.
- **Limit: the learning is supposed to take no time.** In reality, it would end about one minute or more after the start of the next slot at the open.

### How long do the habits of a day last? (measured before the test, exploratory)
- Simple count model, fitted on one day and measured on a later day. NQ, 11 weeks, 40,000 rows at 60 places of each day. Loss compared with the day before:

| Age of the habits | Loss | Days that are worse |
|---|---|---|
| 2 days | +0.035 bit | 25 of 33 |
| 3 days | +0.066 bit | 18 of 22 |
| 4 days | +0.084 bit | 10 of 11 |
| 7 weeks | +0.276 bit | 38 of 40 |
| 28 weeks | +0.283 bit | 28 of 28 |

- The habits wear out little by little, and not in one night. The mean at 7 weeks is pulled up by one pair of weeks (March to April 2026: +1.14).
- It is about the messages, not about the price. Script: `data/tmp_phase10/checks/habit_age.py`.

## 2026-12-27: Same-day learning test, code, before any result

- `configs/continual/same_day.yaml`, `scripts/run_same_day.py`, `scripts/report_same_day.py`, in `src/continual/`: `same_day_plan.py`, `slot_blocks.py`, `slot_measure.py`, `timeline_run.py`, `same_day_measures.py`, `same_day_experiment.py`, and `src/evaluation/same_day_report.py`. One new function in `stream_rows.py` (`count_before`). 9 new tests in `tests/`, 6 in `tests_torch/`: 273 tests expected on the Mac.
- A run is a list of actions: learn a slot, measure a slot. **It stops with an error if a message to measure was already learned.** The week of June is opened only after the choice of the settings (tested).
- One save every 4 minutes. A stopped run gives exactly the same measures and the same weights as one that was not stopped (tested).
- Test for the future: all the messages after a slot are changed, and the measures until this slot stay exactly the same.
- **Separate code** (transformer, AdamW and measure by hand, float32), pieces of 2026-04-21 and 04-22: same losses to 5 decimals after 8 steps, for today and yesterday. The random draw of the blocks was the one of `src/`, and each block was checked to be inside its slot.
- The code runs on small pieces of the week of April (5,000 NQ messages per slot). These numbers are not a result, and no setting was changed after them. June was not measured: only its messages were counted.
- Computed for the Mac: 5 h 40 to 7 h 15, depending on the settings that are kept.

## 2026-12-27: Same-day learning test, results

- Run on the Mac: about 7 h. No setting was changed after a result. Report: `reports/same_day_learning.md`. Settings chosen on the week of April: today 0.0003 and 2 passes, yesterday 0.0001 and 2 passes.

| Week of 2026-06-07, 09:30-16:00, bits per message | All | 06-09 | 06-10 | 06-11 | 06-12 |
|---|---|---|---|---|---|
| Frozen | 6.307 | 6.397 | 6.139 | 6.201 | 6.481 |
| Yesterday (control) | 6.129 | 6.182 | 6.106 | 5.924 | 6.330 |
| Today | 5.951 | 6.026 | 5.868 | 5.815 | 6.081 |
| Nightly | 6.301 | 6.460 | 6.201 | 6.042 | 6.416 |
| Continuous | 5.886 | 5.977 | 5.823 | 5.729 | 5.970 |

- **Success: the three conditions are reached.** Today against yesterday: +0.178 bit [0.155, 0.203], 0.01 was needed, and the gain is above 0 on the 4 days (+0.109 to +0.249).
- Continuous against today: +0.065 [0.060, 0.072], above 0 on the 4 days. So keeping the days before helps, on top of the same day.
- The gains of today against yesterday are mostly in the distance (0.08 bit), the time (0.04) and the new distance (0.03).

### What the test does not say
1. **Nothing about the price.**
2. **"Same day" is not only "the habits of the large institutions".** Today's messages also have the volatility and the activity of today. This test does not separate the two.
3. **Nightly is not a good test of "one update per night".** It is not better than frozen (+0.006 [-0.015, 0.029]), but yesterday is (+0.178). Probable reason, not proven: nightly has just learned the evening and the night before it is measured, or the end of the day before, and these hours are not like the open. Yesterday always learns the same hours of the day. So "continuous against nightly" (+0.415) is too flattering, and is not used. It is a weakness of the design by Claude.
4. The learning is supposed to take no time. One seed. 4 days of one week.
5. 2 passes is the largest number that was tried: more could be better. No new try on these two weeks for this question.

### Checks (a result this large was first treated as a leak)
- Separate code reads the saved measures: same losses, same gains, same intervals. The numbers of messages are those counted before the test.
- **Small training by hand** (no `src/`, transformer and AdamW by hand, float32, other random sequences): 400 sequences of 08:30-10:30, of 06-10 or of 06-09, then a measure on 60 sequences of 06-10 from 10:30 to 11:00. Before 6.490, after yesterday 6.438, after today 6.165. Today against yesterday: +0.273 +/- 0.011, above 0 in the 60 sequences.
- The learned sequences end before the first measured message (checked on the times).

## 2026-12-27: Transformer that reads the book, rules fixed before any result

### Why (question of Alexandre)
- Today, a token knows the spread, the two best sizes, the imbalance of levels 1 to 5 and the mid move. It does not know the 10 levels.
- Measured on 4 training days, 09:30-11:30, NQ: share of the orders of the visible book whose last message is older than the last 2048 messages. Best price: 5 to 7%. Levels 2 to 5: 16 to 29%. Levels 6 to 10: 42 to 60%. The model cannot find them back in its context.
- So the book is also a memory of the past. It is not proven that it helps.

### Rules
1. Each message also gives the 10 levels of each side: size, number of orders, and distance to the best price of the same side. 60 numbers, no absolute price, nothing fitted on the data.
2. The book is the one after the message, as for the other fields. In the middle of an event, it is the book before the event.
3. A small network (60 to 256 to 256) turns them into a vector, added to the vector of the message. **The book is read, never predicted.**
4. Everything else is the same as `nq_2passes`: sessions, seed, blocks, 2 passes, settings, first values of the other weights.
5. **Rule**: the book helps to predict the next message if it wins at least 0.05 bit on the 10 validation days. Whatever the answer, it says nothing about the price: this is decided in phase 9, with the success rule of phase 9.
- Known limits: one seed. The validation days have already been used for the number of passes and for the same-day test.

### Code, before any result
- One command: `scripts/run_book_pretraining.py` (book of the first session, check by heart, books of all the sessions, pre-training, report). It goes on after a stop. Config: `configs/training/weeks_nq_book.yaml`. New: `src/tokenizer/book_file.py`, `src/pipeline/book_files.py`, `src/evaluation/book_pretraining_report.py`, `scripts/build_books.py`, `scripts/report_book_pretraining.py`. 4 new tests in `tests/`, 6 in `tests_torch/`: 277 tests expected on the Mac.
- When a book file is written, the two best sizes of every message are compared with the tokens. The program stops at the first difference.
- Separate code, session of 2025-10-07: the 60 numbers of 30,000 random messages are found again from the merged file and the book states, without the pointers. 0 difference. No value was cut at 255.
- Tests: another book at one message changes no loss before this message. The other weights start with the same values as without the book.
- Not tested: the speed on the Mac. Size of the new files: about 56 GB (computed).

## 2026-12-28: Transformer that reads the book, results

- Run on the Mac: books of the 55 sessions in about 3 minutes, pre-training 92,755 steps, about 6 h 40. The book costs 1 to 2% of speed. Report: `reports/pretraining_weeks_nq_book.md`.

| Mean of the 10 validation days, bits per message | Without the book | With the book | Gain |
|---|---|---|---|
| Every message | 6.205 | 6.164 | 0.041 |
| First message of each event | 6.586 | 6.545 | 0.041 |
| 5 days of April | 6.097 | 6.075 | 0.022 |
| 5 days of June | 6.312 | 6.253 | 0.059 |

- **The rule is not reached**: 0.041 bit, and 0.05 were needed. The rule is not changed after the result. `nq_2passes` stays the reference model.
- The gain is real but small: above 0 on the 10 days, from 0.017 to 0.078 bit.
- It comes mostly from the distance (0.030 bit of 0.041). The action, the side and the time win 0.004 or less each.
- The gain is larger at night (0.05) than from 09:30 to 16:00 (0.03 to 0.04), and larger in June than in April. The causes were not searched.
- **Separate code** (numpy, transformer and network of the book by hand, float32), 300 random sequences of the 10 days: 6.204 without, 6.164 with, gain 0.041 +/- 0.003. The two models are measured on the same messages.
- One seed. Nothing here is about the price: the side of the next message is almost not better predicted (0.002 bit), but this is not the direction of the price.

## 2026-12-28: Phase 9 on the 11 weeks, prediction of the NQ price, rules fixed before any code and any result

### Approved by Alexandre
1. **Split.** Training: the first 8 training weeks. Choice (settings, stop of the training, confidence limits): week of 2026-03-01. Test: weeks of 2026-04-19 and 2026-06-07.
2. **Main test**: 10 s, 09:30-16:00. **Second test**: 1 min, same hours.
3. **References without transformer**: logistic regression and LightGBM. Versions 0, 1 and 3 of phase 6, and two new ones. Version 5 = 3 + the last 10 seconds. Version 6 = 3 + the 10 levels of the book.
4. **Transformer `messages`**: `nq_2passes`, fine-tuned on the price, last 2048 messages.
5. **Transformer `summaries`** (idea of Alexandre, shape of 2026-12-24): the same, and 40,320 older messages in 240 summaries that grow with the distance: 40 blocks of each size 16, 32, 64, 128, 256 and 512. It covers about 47 s at 09:30-10:30 and 101 s at 10:30-16:00.
6. **Success rule, for every question**: at least 1 point of skill, an interval that excludes 0, and a gain above 0 in each of the two test weeks.

### Questions, for each horizon
- Version 5 against 3 (does 10 s of past help?), and 6 against 3 (do the 10 levels help?), for each of the two kinds of reference.
- `messages` against the best reference. The best reference has the lowest loss on the choice week. The test weeks are not used to choose it.
- `summaries` against `messages`: do the summaries help? And `summaries` against the best reference.
- The two transformers read more past than version 3 can (at least `summaries`). This is why version 5 exists.

### Details decided by Claude before any result
- **Every model is compared on the same decisions, one every 5 seconds.** Before, the test had one every second. Two neighbours have almost the same label, and the transformers would need more than one hour to predict all of them.
- References: trained on one decision every 5 seconds of the whole session, with mirror rows. Same settings to try as in phase 6. Choice of the setting on the whole sessions of the choice week.
- Version 5 adds 6 numbers: move, OFI, flow, number of messages, range and volatility of the last 10 seconds. Version 6 adds 58: for each level, difference and sum of the two sides (sizes, numbers of orders, distances).
- Transformers: one decision every 20 seconds with another start at each pass, normal and mirrored, 32 per step. At most 2 passes, 8 controls per pass on the choice week, stop after half a pass without progress at any horizon. The other settings are those of the fine-tuning of 2026-12-24: 0.00003 for the transformer, 0.001 for the new parts.
- **How a summary is made**: a small table per field, the fields of a message are added, a small network mixes them, then the mean and the largest value over the block. The age and the duration of the block are added. The order inside a block is lost. The summaries learn on the price only, with the rate of the new parts.
- One seed. Direct answer only (up, down, neither): the price steps come later.

### Known limits
- The transformer was pre-trained on the messages of the choice week, and the shape of the day of the labels uses it too. The test weeks are not concerned.
- The two test weeks were already read for the messages (number of passes, same-day test, book), never for the price.
- Many questions are asked at once: a single success must be confirmed with other seeds and a placebo before any conclusion.

### Code, before any result
- One command: `scripts/run_price_weeks.py`. Config: `configs/price/weeks_nq.yaml`. It goes on after a stop. First step: a check of the two transformers on the Mac (same scores on the CPU and on the GPU, a few decisions learned by heart, speed).
- New: `src/features/price_features.py`, `src/models/past_summaries.py`, `src/evaluation/price_report.py`, and in `src/training/`: `price_days.py`, `price_reference.py`, `past_blocks.py`, `price_finetuning.py`, `price_check.py`. 11 new tests in `tests/`, 9 in `tests_torch/`: 288 tests expected on the Mac.
- Separate code on 2025-10-07 and 2026-01-12, raw book states and tokens: the 58 numbers of the levels of 3,000 random decisions, and the last 10 seconds of 600 of them. 0 difference.
- Tests: the blocks and the last 2048 messages together are exactly the messages of the file, up to the last one known at the decision, normal and mirrored. A stopped training gives the same predictions.
- The two transformers and the references were run on small real pieces of August 2025 (training days). No test week was read.
- 187,196 decisions for the training of the references are in the compared window (656,824 on the whole sessions), 23,400 for the choice and 46,790 for the test, at 10 s.
- Time on the Mac (estimated): references about 1 h, then 7 to 14 h for the two transformers.

## 2026-12-29: Phase 9 on the 11 weeks, results

- Run on the Mac: references about 17 minutes, `messages` about 6 h, `summaries` about 9 h. The two transformers did their 2 passes. No setting was changed after a result. Report: `reports/phase9_weeks_nq.md`.
- Best reference, chosen on the choice week at the two horizons: logistic regression, version 5 (with the last 10 seconds).

| Skill against the naive model, 09:30-16:00, 10 test days | 10 s (main test) | 1 min (second test) |
|---|---|---|
| Logistic, version 3 | 3.06% | 1.68% |
| Logistic, version 5 (best reference) | 3.26% [2.73, 3.80] | 1.77% [0.95, 2.64] |
| Transformer `messages` | 3.78% [3.16, 4.40] | 2.78% [2.05, 3.54] |
| Transformer `summaries` | 4.11% [3.55, 4.69] | 2.86% [2.04, 3.74] |

### Main test, 10 s: the rule is not reached
- `summaries` against the best reference: **+0.85 point [0.70, 1.01]**, and 1 point was needed. Above 0 on the 10 days (0.4 to 1.7).
- `messages` against the best reference: +0.52 [0.22, 0.82], but -0.19 in the week of April.
- `summaries` against `messages`: +0.33 [0.07, 0.59]. +0.79 in April, -0.13 in June. Not proven.

### Second test, 1 min: the rule is reached
- `summaries` against the best reference: **+1.09 [0.84, 1.35]**, +0.68 in April and +1.51 in June, above 0 on the 10 days.
- `messages` against the best reference: +1.01 [0.62, 1.39], +0.02 in April and +2.01 in June.
- **It is not a conclusion yet**: one seed, no placebo. A large part comes from a few days of June where the reference is bad (06-09: -1.05%, 06-10, day of the CPI: -3.07%). Counting one number per day, the standard error is 0.35 point for `summaries` and 0.53 for `messages`.
- `summaries` against `messages`: +0.09 [-0.25, 0.41]. No help seen.

### The other questions
- **10 s of past** (version 5 against 3): a small help, +0.20 (logistic) and +0.50 (LightGBM) at 10 s. Below the rule. At 1 min, LightGBM reaches +1.02 but it is -0.82 in June.
- **10 levels of the book** (version 6 against 3): +0.27 and +0.17 at 10 s. Below the rule.
- LightGBM is not stable: some settings stop after very few trees, because the choice week does not look like the training. Its comparisons must be read with caution.

### What matters most
- **All the skill is still in the size.** Direction part of the transformers: between -0.03% and +0.01%. AUC of the direction: 0.509 and 0.511 at 10 s, 0.503 and 0.505 at 1 min.
- **No trade rule earns money.** At 10 s, the gain before costs of the shown models is at most 1.4 ticks, for a cost of 3.8 to 6.5 ticks. The only positive line (`messages`, 1 min, top 1%: +1.59 ticks) has 111 trades and an interval of [-8.31, 11.75]: it is not a result.
- So the transformer is better than the references to say **if** the price will move, and not **where**.
- For the first time in the project, a transformer is above the best reference in the two test weeks and at the two horizons (`summaries`).

### Checks with separate code (no `src/`)
- Scores from the labels and the saved probabilities: same skills, same differences, same intervals (0.01 point).
- The two transformers and the network of the summaries by hand, from the saved weights and the token files, 24 random test decisions for each model: same probabilities, 0.003 of difference at most (bfloat16). No message after the decision is read by this code.

### Limits
- The two test weeks have now been read for the price. Each new model tried on them makes a success by luck more probable. The final test is not touched.

## 2026-12-29: Same-day learning on the price, rules fixed before any result

### Question and model (approved by Alexandre)
- Does the transformer with summaries predict the price better if it goes on learning during the week, until the last half hour? This model only: the fewer the models, the smaller the risk of a success by luck.
- The frozen results of this morning stopped learning in January 2026.

### Versions
1. **Frozen**: the model of phase 9, never changed.
2. **Continuous**: starts from the frozen model on Monday, learns every slot of 30 min that is over, keeps the days before.
3. **Late (control)**: the same model 24 hours before. On Wednesday at 10:00, it has learned everything until Tuesday 10:00. One single training gives continuous and late, so their only difference is how fresh the learning is.
4. **Recalibrated**: the frozen model with its size corrected by two numbers, fitted on the decisions of the week whose answers are known. It is the simplest way to learn during the week. Without it, continuous could win only because the market moves more or less than in 2025.

### What is learned in a slot
- **Prices**: one decision every 10 seconds, normal and mirrored. **Only the decisions whose answer at 1 min is known at the end of the slot.** The last minute is learned with the next slot.
- **Messages**: all the messages of the slot, as in the pre-training, with a rate to choose: 0 (prices only), 0.00003 or 0.0001.
- The fine-tuning had removed the heads of the next message. They come back from `nq_2passes` and learn for 1,500 steps on the week of 2026-01-11, while the transformer does not change.

### Rules
1. **Settings week**: 2026-03-01, Tuesday to Friday. One choice only: the message rate with the lowest loss of continuous at 10 s.
2. **Test**: weeks of 2026-04-19 and 2026-06-07, Tuesday to Friday, 09:30-16:00, same decisions as in phase 9 (one every 5 seconds). Main test at 10 s, second test at 1 min. The weights of phase 9 kept at 10 s are used for the two horizons.
3. **Three questions, with the success rule of phase 9** (at least 1 point of skill, interval above 0, above 0 in each week): continuous against frozen (does learning help?), continuous against late (does the same day help?), continuous against recalibrated (is it more than the level of the volatility?).
4. **The idea of Alexandre succeeds only if the three questions are a success at 10 s.** Continuous against the best reference is shown too, without a rule: this reference does not learn during the week.
5. A success must be confirmed with other seeds and a placebo.

### Details decided by Claude before any result
- Price steps: 32 decisions, 0.00001 for the transformer and 0.0001 for the answers and the summaries. Message steps: 8 sequences of 2048 messages. Two optimizers, steps mixed inside a slot, warm-up of 100 steps, then rates that do not change. One pass, one seed.
- The correction of the recalibrated version is pulled towards "no correction" with the strength of 200 decisions.

### Known limits
- The pre-training has already read the messages of the settings week. So the gain of the message steps can look smaller there than on new weeks.
- The two test weeks were read once for the price. Late has learned one day less than continuous.
- The learning is supposed to take no time. In reality, it would end after the start of the next slot.

### Code, before any result
- `scripts/run_same_day_price.py`, `scripts/report_same_day_price.py`, `configs/continual/same_day_price.yaml`, in `src/continual/`: `price_plan.py`, `price_learning.py`, `price_experiment.py`, and in `src/evaluation/`: `recalibration.py`, `same_day_price_report.py`. 6 new tests in `tests/`, 6 in `tests_torch/`: 294 tests expected on the Mac.
- The run stops if a slot to measure was already learned, or if the frozen model does not give the predictions of phase 9 again on the settings week.
- Tests: other messages and other answers after a slot change no prediction until this slot. A stopped run gives exactly the same predictions. The price steps do not change the heads, and the message steps do not change the answers and the summaries.
- Tried on a small real piece of August 2025 (a training week): the heads of the pre-training still read the fine-tuned transformer (6.32 bits), and the two kinds of steps work. No test week was read.
- Computed for the Mac: 7 to 9 h.

## 2026-12-29: Same-day learning on the price, results

- Run on the Mac, no setting changed after a result. Report: `reports/same_day_price.md`. The frozen model gives the predictions of phase 9 again (difference 0.0000).
- Message rate kept on the settings week: 0, so the model learns the prices only. Loss at 10 s: 1.0528 (0), 1.0533 (0.00003), 1.0543 (0.0001). On these same days, the frozen model has 1.0496 and the recalibrated one 1.0479: learning already made the model worse on the settings week.

| Skill against the naive model, Tuesday to Friday, 8 test days | 10 s | 1 min |
|---|---|---|
| Frozen | 4.32% | 3.15% |
| Late (24 hours before) | 4.29% | 3.66% |
| Continuous | 4.69% | 4.07% |
| **Recalibrated (two numbers)** | **5.15%** | **4.32%** |

### The three questions: the rule is not reached for any of them, at the two horizons
1. **Continuous against frozen**: +0.37 [0.02, 0.74] at 10 s, +0.92 [0.35, 1.49] at 1 min.
2. **Continuous against late**: +0.40 [0.04, 0.78] at 10 s, +0.41 [-0.09, 0.94] at 1 min.
3. **Continuous against recalibrated**: -0.46 [-0.70, -0.21] at 10 s, -0.25 [-0.61, 0.11] at 1 min. The simple correction is better.
- Recalibrated against frozen: +0.83 [0.62, 1.05] at 10 s, above 0 on the 8 days. +1.17 [0.78, 1.56] at 1 min.
- **What the model learns during the week about the price is not more than the level of the volatility.** Two numbers do it better than the training of 5.5 million weights.
- The direction does not change: AUC of 0.507 to 0.510 at 10 s. No trade rule earns money.

### The same correction on the other models (exploratory, computed after the result)

| Skill, same 8 days | 10 s, raw | 10 s, corrected | 1 min, raw | 1 min, corrected |
|---|---|---|---|---|
| Logistic, version 5 | 3.38% | 4.52% | 1.89% | 3.59% |
| LightGBM, version 5 | 3.66% | 4.73% | 1.44% | 3.09% |
| Transformer `messages` | 3.98% | 4.61% | 3.06% | 3.48% |
| Transformer `summaries` | 4.32% | 5.15% | 3.04% | 4.28% |

- **This weakens the success of this morning at 1 min**: `summaries` against the best reference was +1.09. When the two are corrected, it is +0.69 [0.43, 0.95], below the rule. A part of the gain was only the level of the volatility.
- `summaries` against the corrected reference at 10 s: +0.63 [0.46, 0.81], above 0 on the 8 days.
- **The summaries look useful once the level is corrected**: against `messages`, +0.54 [0.31, 0.78] at 10 s and +0.80 [0.47, 1.14] at 1 min, above 0 in the two weeks. Without the summaries, the transformer is not better than the corrected logistic regression (+0.09 and -0.11). Exploratory: not a proof.
- From now on, every model must be compared with a corrected reference, and not only with a frozen one.

### What this test does not say
- **Learning the messages of the day was not tested on new weeks for the price.** The rate 0 was kept on a week whose messages were already in the pre-training, so the messages could help less there. The rule was fixed before, it is not changed.
- The weights at 10 s are used at 1 min too. One seed. 8 days.

### Checks
- Separate code (no `src/`): same skills, same differences and same intervals (0.02 point), with the correction written again in another way (0.01 point).

## 2026-12-29: Price steps, two rules approved, and check of a writer without information

### Approved by Alexandre
1. Every model is compared with a reference that is corrected too (two numbers, level of the volatility).
2. The weeks of April and June were already used several times for the price. A success on them is provisional until the final test.

### The words (NQ, 09:30-16:00, 9 training weeks, no overlap, no model)
- Fixed lines at each quarter of the barrier. A word = the next line that is touched. Line +4 = barrier up, line -4 = barrier down.
- The labels come back again: 122,848 decisions, 0 difference. 11.1 words per decision at 10 s, 12.2 at 1 min. 95% have at most 24 and 26 words, the longest 93.
- The overshoot matters. At 10 s, the next word has the same direction in 49% of the cases when the price stops exactly on the line, 55% when it is up to 0.25 step past it, 63% from 0.25 to 0.5, 75% from 0.5 to 1.

### Check approved on 2026-12-27: a writer without information must give back the shares of the labels
Count tables from the 8 training weeks, 200,000 futures drawn, compared with the same weeks. Lost skill = what the writer loses only because it writes badly. No information about the market can be lost here, so it must be close to 0.

| How the time of a word is written | Neither at 10 s (real 25.3%) | Lost at 10 s | Neither at 1 min (real 21.8%) | Lost at 1 min |
|---|---|---|---|---|
| Share of the horizon, 16 cases | 36.5% | 2.68 points | 34.7% | 3.76 points |
| Share of the time that is left, 16 cases | 29.2% | 0.35 point | 26.5% | 0.58 point |
| The same, 16 cases, time drawn among the real times of the case | 27.1% | 0.08 point | 23.9% | 0.15 point |
| **The same, 32 cases** | **26.4%** | **0.04 point** | **23.2%** | **0.09 point** |

- **The first way fails**: 15 to 16% of the futures go past the horizon, and the writer loses more than what the summaries win. Without this check, we would have blamed the transformer.
- The writers that also know the number of words and the last time lose a little more (0.10 and 0.17 with 32 cases). Not explained.
- The number of futures also costs: about 1/N nat for 3 answers, so 0.09 point with 1,000 futures and 0.02 with 4,000 (computed, not measured).

### Rules of the test, proposed, not approved yet
1. **Word**: direction, share of the time that is left (32 cases), overshoot (5 cases), or "not finished". Cases computed on the 8 training weeks only.
2. **Writer**: a small network that reads the state of the transformer, the words already written, the line and the time that is left. One per horizon.
3. **Same conditions as the direct answer of phase 9**: same transformer with summaries, same start, same decisions, same passes, same seed. Only the way to answer changes. Stop on the week of 2026-03-01.
4. **Probability**: 4,000 futures per decision, then counted.
5. **Success**: steps against direct answer, the two corrected, at 10 s: at least 1 point, interval above 0, above 0 in the two weeks. Second test at 1 min. If not reached, the direct answer stays.
6. **Before the training**: the writer without information, with the final code, must lose less than 0.2 point at the two horizons.
- **Expected**: the direction will probably not appear, because the messages read are the same. What can help: about 11 words to learn from per decision, and not one label.
- Separate code: `data/tmp_phase10/checks/price_steps_*.py`.

## 2026-12-29: Price steps, rules approved, and code, before any result

- **The 6 proposed rules of the entry above are approved by Alexandre.** They do not change any more.
- One command: `scripts/run_price_steps.py`. Config: `configs/price/steps_nq.yaml`. It goes on after a stop. Order: steps of the training weeks, checks, training, report. The checks stop everything if the writing loses more than 0.2 point, if the GPU and the CPU differ, or if a few decisions are not learned by heart.
- New: `src/labels/price_steps.py`, `src/labels/step_file.py`, `src/tokenizer/step_words.py`, `src/models/step_writer.py`, `src/models/future_drawing.py`, `src/models/step_transformer.py`, `src/evaluation/step_report.py`, and in `src/training/`: `step_config.py`, `step_words_data.py`, `step_finetuning.py`, `step_check.py`. Two small changes: `price_path.py` (search from a given row) and `finetuning_run.py` (the loss is in its own function, same computation).
- 3 new tests in `tests/`, 5 in `tests_torch/`: 297 tests expected on the Mac.

### Details decided by Claude before any result
- The writer is a small memory network (GRU, width 128). It answers the time first, then the direction, then the overshoot. Loss = mean per word, the same weight for the two horizons.
- The controls on the choice week draw 500 futures per decision and use the loss of the labels, as for the direct answer. The report uses 4,000 futures.
- The cases of the words come from the whole sessions of the training weeks, one decision every 20 seconds. The price path of the test weeks is never cut into steps.

### Checks
- Separate code (plain walk, no `src/`), 9 weeks, 122,848 decisions: same number of words, same directions, same times and overshoots (0.000002 of difference at most). The steps also give back every label of the 45 sessions, one decision per second.
- **Writer without information, with the final code** (Linux, 10 s): it loses 0.002 point, and 0.2 is the limit. The Mac does this check again at the two horizons.
- Tests: a word never reads the next ones, the drawn futures have the same shares as futures written one by one, the start is exactly the one of the direct answer, and a stopped run gives the same predictions.
- Complete model on a real day of August 2025 (CPU): it learns 4 decisions by heart. Report tried with the direct answer in the place of the steps: difference 0, and the same skills as the separate code (`data/tmp_phase10/checks/price_steps_scores.py`).
- Not tested: the speed on the Mac. Estimated: 10 to 13 h. The check prints a better estimate before the training.

### Small trial before the training (exploratory, choice week only, no test week read)
- Same small network and same 42 hand-made numbers (version 5), 10 s. Direct answer, 3 seeds: 4.1 to 4.2% of skill. Steps, one seed, after 4 passes: 3.76% with 400 futures, so about 4.0% without the noise of the draws (computed).
- **So with the same information, writing the steps is not better than the direct answer here.** The trial was stopped after 4 passes of 6. It makes a success of the rule less probable. The rules do not change.

### Mistake by Claude: the git folder
- When the code was copied, a hidden `.git` folder of the working copy was written over the one of the repo. The commits and the branch `main` are intact. `.gitignore`, `HEAD` and the index were put back from the last commit. The address of the remote was lost: Alexandre must add it again.

## 2026-12-31: Price steps, results

- Run on the Mac: checks passed (the writer without information loses 0.004 point at 10 s and 0.001 at 1 min), 297 tests passed. The stop rule ended the training after 1.38 passes of 2. Weights kept: 0.75 pass at 10 s, 0.88 at 1 min. No setting was changed after a result. Report: `reports/price_steps_nq.md`.

| Skill against the naive model, 10 test days, corrected | 10 s (main test) | 1 min (second test) |
|---|---|---|
| Logistic, version 5 | 4.20% | 3.23% |
| Transformer with summaries, direct answer | 4.80% | 3.91% |
| **Transformer with summaries, price steps** | **5.00%** | **3.96%** |

- **The rule is not reached.** Steps against the direct answer: +0.20 [0.07, 0.33] at 10 s, and 1 point was needed. +0.05 [-0.13, 0.23] at 1 min. **The direct answer stays**, as written before.
- At 10 s, the gain is small: above 0 in the two weeks, but on 7 days of 10 only.
- Without the correction: +0.50 [0.30, 0.71] at 10 s. More than half of it is only the level of the volatility.
- **The direction is still not predicted**: AUC of 0.502 at 10 s and 0.499 at 1 min. At 10 s, the direction part of the steps is even a little below 0: -0.04% [-0.07, -0.01].
- No trade rule earns money: between -1.5 and -5.3 ticks per trade after costs.
- The small trial of 2026-12-29 did not see any gain. The real test sees a very small one, far from the rule.
- Exploratory, after the result: the mean of the two answers has 5.08% at 10 s and 4.11% at 1 min. Not used.

### Checks
- Separate code (no `src/`): same skills, same differences, same intervals (0.01 point). The predictions of the Mac were not computed again by hand.

### What all the tests on the price say together
- Logistic regression, LightGBM, transformer, 40,320 messages of past, same-day learning, price steps: all of them predict **if** the price will move, none of them predicts **where**.
- The weeks of April and June have been used too many times for the price. Proposed: no other price model on them.
