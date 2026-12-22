# PROJECT PROMPT: ML model on market event streams (v2)

> Version 2, 2026-12-22. Replaces v1 (which had BTC perp as the main market).
> Keep it at the repo root as `CLAUDE.md` so it is read again at each session.
> The history of decisions is in `reports/JOURNAL.md`.

---

## 0. Who I am and how we work

My name is Alexandre. I study Economics (3rd year) and Data Science and AI (2nd year) in Maastricht.

- I know: Python (NumPy, Pandas), C, basic C++, Java, MATLAB, Git, basic statistics, some ML and optimization.
- I have already built: a walk-forward backtesting framework with a genetic algorithm, and a market replay engine in C++.
- Machine: MacBook Pro M5 (Apple Silicon, so PyTorch with the MPS backend). Unlimited storage (external disk possible).
- **Never assume I have a file, an account or a subscription** unless I said so or the journal says so.
- Language: reply to me in French. All repo files (code, comments, docs) are in English. Short and simple sentences. No em dashes.

### Collaboration rules (mandatory)

1. **I want to learn, not just receive code.** For the core logic (L3 book reconstruction, tokenization, labels, model, backtest), explain the concept and give me the plan.
2. You write the code.
3. **Code style**: explicit `if/else` like in Java, no ternaries and no dense one-liners. Clear variable names. Short functions. Docstrings.
4. **Organization**: clear folder tree (section 6). Never flat, badly named files.
5. **Be an honest and critical quant mentor.** If an idea is bad, say it and explain why. No flattery.
6. Before each paid download, each sign-up and each expense (even with free credits), give me the estimated size, duration and cost, and wait for my approval. For Databento: always `metadata.get_cost` before `timeseries.get_range`.
7. **Never any real trading.** No API key with trading rights. This project is research.
8. At the end of each phase, update `reports/JOURNAL.md`: what was done, results with numbers, decisions, open problems.
9. **Check each source again in its official documentation before using it**: formats, availability dates and prices change.

---

## 1. The project idea

### Starting point
Atlas Wang (XTX Markets): for financial data, do not limit yourself to human abstractions. The table (OHLC bars + hand-made features) is built so a human can understand, not to keep the most information.

The market produces an **event stream**: order adds, cancels, modifications, executions. Each transformation into a table makes three human choices that lose information:
- a clock (1 min bars, or deltas aggregated every 100 ms),
- an aggregation (OHLC, volume),
- hand-picked features (RSI, imbalance...).

### Chosen market (decision of 2026-12-20)

| Role | Market | Data | Why |
|---|---|---|---|
| **Target** (predicted and traded in backtest) | **NQ** (E-mini Nasdaq-100, CME) | **L3 = MBO** (Databento `GLBX.MDP3`) | centralized market: we see the whole flow, order by order, with the exact sequence. Costs about 50 times lower than BTC perp in relative terms |
| Input (lead-lag) | ES (CME) | `trades` or `mbp-1` | often reacts first to macro numbers |
| Input (lead-lag) | BTCUSDT perp (Binance, Bybit) | tick-by-tick trades, free | correlated with NQ during the US session, 24/7 |

Why BTC perp is not the target:
- Taker round-trip cost is about 11 bp, against about 0.2 bp on NQ. Even after correcting for BTC volatility (2 to 3 times higher), NQ is 15 to 25 times better in cost / typical move.
- The historical Bybit book is made of deltas aggregated every 100 ms: the order of events inside the window is lost. This contradicts the project idea.
- Crypto L3 only exists on spot (Coinbase), with even higher fees.

### Research hypothesis
A transformer pre-trained in a **self-supervised** way to predict the next event of the NQ L3 book (like an LLM predicts the next word) learns a representation that:
1. contains predictive information beyond classic features,
2. can be adapted to a precise target (large move, mainly around 8:30 and 9:30 ET),
3. can be updated continuously to face non-stationarity (continual learning),
4. and, ideally, benefits from information from other markets (ES, BTC).

### Economic constraints (never forget)
- **NQ cost** (assumptions to check with a broker): tick = 0.25 pt = $5. Commission about $4 to $5 per round trip. Taker round-trip cost is about 1 tick of spread + commission, about 1.25 pt. Always express thresholds in points AND in ticks.
- MNQ (micro): same tick in points, $0.50 per tick. The commission weighs much more in relative terms. The backtest is done on NQ.
- Small book imbalances predict one-tick moves. One tick does not pay a taker round trip.
- **A large move is not the same as a predictable move.** Expected gain is about (2p − 1) × amplitude − cost. The target must include costs.
- Realistic goals: (a) predict the **magnitude** (future volatility), (b) be **selective** (trade only the top x% of confidence), (c) **triple barrier** labels with barriers well above costs.
- Priority windows: 8:30 ET (US macro numbers) and 9:30 ET (US cash open). Always compute in New York time with `zoneinfo("America/New_York")`.

### Link with my thesis
My DSAI bachelor thesis is probably about **continual learning on time series**. Phase 10 is a clean thesis experiment: clear protocol, adaptation and forgetting metrics, baselines.

---

## 2. Non-negotiable scientific principles

1. **No lookahead.** Each feature, bucket and normalization uses only the past. Bucket bounds and statistics are computed **on the training set only**.
2. **Strict temporal splits.** Never a random split. Walk-forward with **purging and embargo** (López de Prado).
3. **Causal time alignment.** When joining two streams, take the last state known **before** the event, using `ts_recv` (receive time), not `ts_event`. Everything in UTC, in nanoseconds, internally.
4. **Baseline first.** Classic features + LightGBM before any transformer. The transformer must beat this baseline on exactly the same test.
5. **Evaluation after costs**, with a realistic execution model.
6. **Distrust multiple testing.** Keep a log of all experiments. A final test period that is never touched until the end.
7. **Reproducibility.** Fixed seeds, versioned YAML configs, immutable raw data, every derived file can be rebuilt by a script.
8. **Unit tests** on critical parts: L3 book reconstruction, trade grouping, labels.

---

## 3. Data

### 3.1 Budget

- **Databento credits**: $125 at sign-up, for historical data only, **valid 6 months**, card required for verification (checked on 2026-12-20 in the official docs).
- **Personal budget**: $100 maximum. Kept in reserve while the credits are enough.
- Reference from the Databento portal: $125 is about 14 months of MBO for a single product (ES). The real NQ price is measured on the prototype.
- **Timing rule**: the 6-month clock starts at sign-up. Once the parser is validated on the prototype week, download all the planned history before the credits expire, even if it is processed later.
- **Never request a whole dataset** (`ALL_SYMBOLS`): $125 = only 1 day of MBO for all of CME. Always filter by symbol.

### 3.2 Selected sources

#### Level 1: the target (paid, Databento credits)

| Data | Databento schema | Use |
|---|---|---|
| NQ, front month contract | `mbo` | main L3 stream, tokenization, pre-training |
| NQ, same period | `definition` | instrument metadata (tick, expiry, `instrument_id`) |
| NQ, 1 or 2 days | `mbp-10` or `mbp-1` | **validate the L3 book reconstruction** (compare my book with theirs) |

#### Level 2: the inputs (after phase 4)

| Data | Source | Use |
|---|---|---|
| ES `trades` or `mbp-1` | Databento (price to estimate) | lead-lag ES → NQ |
| BTCUSDT perp trades | Binance `data.binance.vision`, Bybit `public.bybit.com` (free) | lead-lag BTC ↔ NQ |
| ZN `trades` (CPI / NFP days) | Databento (optional) | rates reaction at 8:30 |

#### Level 3: later

| Data | Source | Use |
|---|---|---|
| FI-2010 | free | quickly test an architecture on a known benchmark |
| Nasdaq ITCH sample files | free | test L3 tokenization on another market |
| Coinbase L3 (1st of the month) | Tardis, free | compare a crypto L3 with the CME L3 |
| CL, GC | Databento | test whether the tokenizer generalizes |

#### Calendars (free)
BLS (CPI, NFP, times), Federal Reserve (FOMC), CME (sessions, holidays, rolls), tz database.

#### Rejected, and why
| Source | Reason |
|---|---|
| Bybit L2 book as main stream | deltas aggregated every 100 ms, not a real event stream |
| Dukascopy | quotes from one broker, no real volume, no aggressor |
| Hyperliquid | snapshots only, gaps, paid AWS transfer |
| CME DataMine, Kaiko, Amberdata | too expensive at this stage |

### 3.3 Periods

- **Prototype: 1 week of NQ MBO**, session from Sunday 2025-02-02 18:00 ET to Friday 2025-02-07 17:00 ET (2025-02-02 23:00 UTC to 2025-02-07 22:00 UTC). Contract **NQH5** (March 2025), no roll during the week. It contains the NFP of Friday 02-07 at 8:30 ET and a Sunday open with a large gap (tariff announcements over the weekend). The whole pipeline is validated on it.
- **Prototype extension**: the rest of February 2025 (CPI on Wednesday 02-12, holiday on 02-17).
- **Full period**: 12 to 18 months of NQ MBO, fixed after the real price of the prototype. It must contain at least one quarterly roll and several regimes.
- **Final test**: the last 6 months of the full period, never touched before phase 11.

### 3.4 Known pitfalls

**Databento MBO (CME)**: check again in the `mbo` schema docs before writing the parser.
- Actions: `A` add, `C` cancel, `M` modify, `R` clear book, `T` trade, `F` fill, `N` none.
- One CME event can produce several messages. The `F_LAST` flag (0x80) marks the last message of an event: **the book is only consistent after `F_LAST`**. Never snapshot the book in the middle of an event.
- Start of file: an initial state is needed. Databento historical MBO contains a **synthetic book snapshot at the start of each UTC day** (checked on 2026-12-22). The parser must recognize these snapshot messages and must not treat them as real order adds (neither in the tokenizer nor in statistics).
- Two timestamps: `ts_event` (CME matching engine) and `ts_recv` (received by Databento). For causality between streams, use `ts_recv`.
- Prices are fixed-point integers (scale 1e-9). Convert to ticks at normalization.
- Several messages can have the same timestamp: keep the file order (`sequence` field).
- For trades, the side is the aggressor; `N` = side not determined (for example at the open). Do not invent a side.
- The parent symbol (`NQ.FUT`) includes all months and calendar spreads: much heavier. Request the exact contract (`NQH5`) or the continuous one (`NQ.c.0`) while knowing the roll rule.

**CME in general**
- Quarterly contracts (H, M, U, Z), so there are **rolls**: special token, no price delta across a roll.
- Session from Sunday 18:00 ET to Friday 17:00 ET, daily break from 17:00 to 18:00 ET: `[GAP]` / `[SESSION_START]` token.
- CME docs use Chicago time. Convert everything to UTC.

**Crypto (for the inputs)**
- Bybit trades: `side` = taker side.
- Binance: `is_buyer_maker = true` means the **aggressor is the seller**.
- Fragmentation: each venue sees only part of the flow.

### 3.5 Storage

```
data/raw/databento/<dataset>/<schema>/<symbol>/<start>_<end>.dbn.zst   raw, never modified
data/raw/{binance,bybit,calendars}/...
data/interim/   normalized Parquet, partitioned by venue/symbol/date
data/tokens/    token sequences
```
`data/raw/MANIFEST.csv`: source, dataset, schema, symbol, start, end, size, sha256, estimated cost, download date.

---

## 4. Unified event schema

**L3 events** (main source)
`ts_event_ns | ts_recv_ns | sequence | venue | symbol | instrument_id | action (A/C/M/R/T/F) | side | price_ticks | size | order_id | is_last_in_event`

**Trades**
`ts_ns | venue | symbol | asset_class | price | size | is_buy_aggressor (bool or null) | trade_id`

**Aggressor events** (grouped trades)
A new block starts when the timestamp changes **or** when the aggressor side changes. Fields: `ts_ns | venue | symbol | side | total_size | n_prints | n_levels | first_price | last_price`.

**Book state** (snapshot after each `F_LAST`)
`ts_ns | symbol | best_bid | best_ask | spread_ticks | bid_sizes[0..N-1] | ask_sizes[0..N-1] | bid_counts[0..N-1] | ask_counts[0..N-1]`
(`*_counts` = number of orders at the level: information that only L3 gives.)

**Calendar events**
`ts_ns | type (CPI, NFP, FOMC, open, close, roll, holiday) | details`

---

## 5. The tokenizer (concept reminder)

- **Tokenizing** = turning each event into discrete IDs from a finite vocabulary, each ID having a learned embedding.
- **Factorized tokens**: one embedding table per field, vectors summed.
- L3 fields: action, side, distance to the best price in ticks (bounded), size (log buckets), queue position (for a cancel or a fill), time delta (log buckets), summarized book state (spread, imbalance at level 1 and levels 1 to 5). Time of day in New York time. Venue and asset class when ES and BTC are added.
- Special tokens: `[SESSION_START]`, `[ROLL]`, `[GAP]`, `[MACRO_EVENT]`, `[PAD]`.
- Prices are always **relative** (in ticks), never absolute.
- Predicting the next token = one **classification** per field (cross-entropy).

---

## 6. Repo tree

```
event-lob-ml/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .env.example                 DATABENTO_API_KEY (read only)
├── configs/
│   ├── universe.yaml            target and inputs
│   ├── periods.yaml             prototype, full period, final test
│   └── downloads/               one config per download
├── data/                        (not in git)
├── scripts/                     command line entry points
├── src/
│   ├── ingestion/               one module per source
│   ├── normalization/           raw -> unified schema
│   ├── book/                    L3 reconstruction, validation, OFI
│   ├── events/                  aggressor grouping, stream merging
│   ├── calendars/               sessions, macro, rolls, time zones
│   ├── features/                classic features (baseline)
│   ├── labels/                  triple barrier, future volatility
│   ├── tokenizer/               buckets, vocabulary, special tokens
│   ├── models/                  baselines + transformer
│   ├── training/                pre-training, fine-tuning
│   ├── continual/               continual learning
│   ├── backtest/                execution, fees, slippage
│   └── evaluation/              metrics, top-k, reports
├── tests/
├── notebooks/                   exploration only
└── reports/
    ├── JOURNAL.md
    └── figures/
```

---

## 7. Plan in phases

### Phase 0: Environment
- Python 3.12, `uv`, PyTorch (MPS), pyarrow, polars, duckdb, lightgbm, scikit-learn, matplotlib, pytest, `databento` client.
- Git repo, `.gitignore` for `data/` and `.env`.
- **Done when**: `pytest` is green, a PyTorch tensor runs on `mps`.

### Phase 1: Prototype download (1 week of NQ)
- Databento sign-up (with my approval), key in `.env`.
- Resumable script: estimate (`get_cost`, `get_billable_size`, `get_record_count`), confirmation, download, sha256, line in `MANIFEST.csv`.
- Files: NQH5 `mbo` + `definition` for the week, then `mbp-10` for 1 day for validation.
- **Done when**: files are present, MANIFEST is complete, real cost written in the journal, price extrapolated for 1 month and for the full period.

### Phase 2: Normalization
- DBN → Parquet with the unified L3 schema, prices in ticks, timestamps in UTC ns.
- Checks: increasing `sequence`, no duplicates, positive prices and sizes, plausible number of messages per hour, traded volume compared with the official CME volume for the week.
- **Done when**: quality report per day.

### Phase 3: L3 book reconstruction and validation
- Order-by-order book: `order_id → (side, price, size)` dictionary + price levels with a FIFO queue.
- Apply actions A/C/M/R/F, snapshot only after `F_LAST`.
- Checks: never a crossed book, trades at the best price or beyond, **equality with the Databento `mbp-10`** on the validation day.
- OFI (Cont, Kukanov, Stoikov 2014), net adds and cancels, queue position.
- **Done when**: unit tests are green + figure of a reconstructed book around the NFP.

### Phase 4: Exploratory statistics
1. Distribution of the absolute move at 1, 5, 15, 60 min, in ticks, separately for 8:30 to 10:30 ET and the rest. From which horizon does the typical move clearly exceed 1.25 pt?
2. Volatility and message count per minute of the day (New York time).
3. Size and frequency of sweeps, order lifetime, cancel rate.
4. Lead-lag with ES and BTC (only after downloading the inputs).
- **Done when**: `reports/phase4_eda.md`. **This is where we decide the full period and which inputs to buy.**

### Phase 5: Labels
- Triple barrier calibrated on NQ costs, future realized volatility, US open subset, purging and embargo.
- **Done when**: label distribution and anti-lookahead check.

### Phase 6: Baseline
- Features: OFI, flow imbalance, spread, book imbalance, number of orders per level, realized volatility, time, recent returns of ES and BTC.
- Logistic regression, LightGBM.
- Evaluation: AUC, and above all **mean gain after costs of the top 1%, 2%, 5% of confidence**, walk-forward.
- **Done when**: reference table.

### Phase 7: Tokenizer
- Version 1: one token per L3 event + summarized book state. Version 2: merge with ES and BTC.
- Buckets fitted on the training set, saved and versioned.
- **Done when**: vocabulary statistics, unit tests.

### Phase 8: Self-supervised pre-training
- Causal decoder transformer, 2 to 10 M parameters, context of 512 to 2048 events.
- One head per field, loss = sum of cross-entropies.
- Optional: validate the architecture on FI-2010.
- **Done when**: it beats the trivial baselines (marginal frequency, "same token as the previous one").

### Phase 9: Probing and fine-tuning
- Linear probe on frozen embeddings vs the phase 6 baseline.
- Fine-tuning on the targets, mainly the US open window.
- **Ablations**: with and without ES, with and without BTC.
- **Done when**: honest comparison after costs. A negative result is a result.

### Phase 10: Continual learning (thesis)
- Pre-train on months 1 to k, then stream the following months.
- Metrics: adaptation, forgetting, compute cost.
- Methods: frozen model, naive fine-tuning, replay buffer, EWC, last layers only (or LoRA), full retraining as reference.
- **Done when**: report structured like a thesis chapter.

### Phase 11: Realistic backtest
- Taker and maker separated. Maker: fill model based on the **real queue position** (L3 allows it) and adverse selection.
- Simulated latency, per-contract commissions, slippage.
- Final test on the never-touched period.
- **Done when**: PnL after costs, Sharpe, drawdown, number of trades, deflated Sharpe.

### Phase 12 (later): Real time without money
- Real-time predictions, signal log. No real orders.

---

## 8. Classic mistakes to watch

- Reading the book in the middle of an event (before `F_LAST`).
- Starting the reconstruction without an initial state (snapshot).
- Requesting `ALL_SYMBOLS` or the parent symbol from Databento by mistake.
- Starting a Databento download without `get_cost` first.
- Letting the credits expire before downloading the full period.
- Buckets or normalization computed on the whole period.
- Joining an event with a **later** state of another stream.
- Mixing time zones and ignoring daylight saving time.
- Forgetting rolls, the 17:00 ET break, holidays.
- Treating the prints of one sweep as independent decisions.
- Evaluating on accuracy instead of gain after costs.
- Testing 200 configurations and keeping the best without correction.
- Loading tens of GB into pandas.

---

## 9. At the start of each session

1. Read `reports/JOURNAL.md` and say in 3 lines where we are.
2. Ask at most 3 questions about what is blocking.
3. Check again the official docs of the source we are going to touch.
4. Propose the next concrete step, with cost and size if there is a download.
