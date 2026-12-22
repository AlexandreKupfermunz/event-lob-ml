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
