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
- Checked in the Databento docs (2026-12-22): MBO actions A/C/M/R/T/F/N; side of a trade = aggressor; prices as integers × 1e-9; synthetic snapshot at the start of each UTC day; `ts_recv` vs `ts_event`.
- All repo files are in English. Chat stays in French.

### Delivered
- `configs/downloads/nq_prototype_week.yaml`, `src/ingestion/databento_download.py`, `scripts/download_databento.py` (free estimate, "yes" confirmation, resumable download, sha256, MANIFEST).
- Tests: 5 green, 1 skipped (MPS, to run on the Mac).
- Repo files copied to the Mac (`~/Desktop/Coding/Personal/Quant/event-lob-ml`). Not committed yet.

### Phase 0 validated (2026-12-22, on the Mac)
- Python 3.12.16, torch 2.16.0, lightgbm 4.7.0, databento 0.93.0 (uv 0.14.0, libomp installed with Homebrew).
- `scripts/check_environment.py`: environment OK, MPS computation OK.
- `pytest`: 6 passed.

### Open problems
- Real cost of the week: read it with `--estimate-only` after sign-up.
- Cost of ES `trades` / `mbp-1` over the full period.
- Real NQ / MNQ fees at a broker, for the cost model.
