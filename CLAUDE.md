# PROJECT PROMPT: ML model on market event streams (v2)

> Version 2, 2026-12-22. Replaces v1.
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

### Chosen markets (decision of 2026-12-20, updated 2026-12-22: ES becomes a second target)

| Role | Market | Data | Why |
|---|---|---|---|
| **Target 1** (built and validated first) | **NQ** (E-mini Nasdaq-100, CME) | **L3 = MBO** (Databento `GLBX.MDP3`) | centralized market: we see the whole flow, order by order, with the exact sequence |
| **Target 2** (same code, book built right after NQ) | **ES** (E-mini S&P 500, CME) | **L3 = MBO** (same dataset, $5.83 for the prototype week) | NQ and ES influence each other. One shared transformer on the merged stream, one head per market |

### Research hypothesis
A transformer pre-trained in a **self-supervised** way to predict the next event of the NQ and ES L3 books (like an LLM predicts the next word) learns a representation that:
1. contains predictive information beyond classic features,
2. can be adapted to a precise target (large move, mainly around 8:30 and 9:30 ET),
3. can be updated continuously to face non-stationarity (continual learning),
4. benefits from the joint NQ + ES stream: does one shared model beat two separate models? Which market helps the other more, and when? Does this relation change over time?

This is **research, not trading**: prediction quality against the baselines comes first. Costs are the second measure (is the effect large enough to matter?).

### Economic constraints (never forget)
- **NQ cost** (assumptions to check with a broker): tick = 0.25 pt = $5. Commission about $4 to $5 per round trip. **The spread is not 1 tick**: measured on the prototype week, 9:30 to 16:00 ET, the median is 2 to 3 ticks and the spread is 1 tick only 1 to 6% of the time. So a taker round trip is about 2 to 3 ticks of spread ($10 to $15) + commission ($5) = $15 to $20, about **0.75 to 1 pt** (3 to 4 ticks). It is higher at night and much higher just after a macro number (up to 147 ticks after the NFP). The backtest must use the real spread at each moment. Always express thresholds in points AND in ticks.
- **ES cost**: tick = 0.25 pt = $12.50. With the same $5 commission, a taker round trip is about $17.50 (the spread is paid on top of the commission). Measured: the ES spread is 1 tick 95 to 99% of the time from 9:30 to 16:00 ET.
- MNQ (micro): same tick in points, $0.50 per tick. The commission weighs much more in relative terms. The backtest is done on NQ.
- Small book imbalances predict one-tick moves. One tick does not pay a taker round trip.
- **A large move is not the same as a predictable move.** Expected gain is about (2p − 1) × amplitude − cost. The target must include costs.
- Realistic goals: (a) predict the **magnitude** (future volatility), (b) be **selective** (trade only the top x% of confidence), (c) **triple barrier** labels with barriers well above costs.
- Priority windows: 8:30 ET (US macro numbers) and 9:30 ET (US cash open). Always compute in New York time with `zoneinfo("America/New_York")`.

### How the model predicts and decides
One model, not one model for trades and one for limit orders: they react to each other, so the same transformer predicts every event type.

```
NQ + ES events -> transformer -> state vector -> head 1: next event           (pre-training)
                                              -> head 2: up / down / neither   (fine-tuning)
head 2 -> expected gain - cost > buffer ? -> long, short or nothing (backtest only)
```

1. **Head 1, pre-training**: predict only the next event, at every position. The goal is not to trade this prediction. The goal is a good state vector.
2. **Head 2, fine-tuning**: predict directly which barrier is touched first within a horizon. It does not generate the events in between.
3. **Several horizons**: 10 s, 30 s (NQ only), 1 min, 5 min, 15 min, one output each. We look for where the signal exists and where it survives costs.
4. **Barriers are not fixed in points**: they scale with the horizon and with the current volatility, computed on the past only.
5. **Decision rule**: expected gain = P(up) x barrier - P(down) x barrier - cost (long side, "neither" counted as 0 at first). Trade only if it is above a buffer. The buffer is chosen on validation data, never on the test.
6. **Ambition for NQ at 10 s, 09:30-10:30**: 70% of winning trades on the top 5% of confidence. A goal, not a forecast. Never tune or stop the model on this number: the choice is made on the gain after costs, on validation data.
7. **Size**: 1 contract. Position sizing and meta-labeling (a second model that filters the signals) come later, if there is a signal.

**Cost does not shrink with the horizon.** Break-even hit rate = 50% + cost / (2 x barrier), if one barrier is always touched. Median absolute NQ move on the prototype week (one volatile week, trade prices, so 10 s is slightly overestimated). Break-even for a cost of 0.75 to 1 pt:

| Horizon | Whole session | Break-even | 9:30 to 11:30 ET | Break-even |
|---|---|---|---|---|
| 10 s | 1.25 pt | 80 to 90% | 3 pt | 62 to 67% |
| 1 min | 2.75 pt | 64 to 68% | 7.75 pt | 55 to 56% |
| 5 min | 6.25 pt | 56 to 58% | 17 pt | 52 to 53% |
| 15 min | 11 pt | 53 to 55% | 28 pt | 51 to 52% |

Working guess, to test in phase 4: the best zone is 1 to 5 min, mainly around the open.

**Not guaranteed**: a vector that is good at predicting the next event may be weak at 15 min. 2048 NQ events are only about 10 s on average. This is the central hypothesis, tested in phase 9 against LightGBM.

**Alternative to compare later**: generate events step by step many times and count the scenarios where the price goes up. 15 min is about 170,000 NQ events, so errors add up. Realistic only for a few seconds.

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
- **Personal budget**: $158 maximum, taxes not included (decision of 2026-12-25: price of the 13 weeks after the credits). About $42.50 of the $125 was spent on the account before the project.
- Reference from the Databento portal: $125 is about 14 months of MBO for a single product (ES). The real NQ price is measured on the prototype.
- **Timing rule**: the 6-month clock starts at sign-up. Once the parser is validated on the prototype week, download all the planned history before the credits expire, even if it is processed later.
- **Never request a whole dataset** (`ALL_SYMBOLS`): $125 = only 1 day of MBO for all of CME. Always filter by symbol.

### 3.2 Selected sources

#### Level 1: the two targets (paid, Databento credits)

| Data | Databento schema | Use |
|---|---|---|
| NQ and ES, front month contract | `mbo` | main L3 streams, tokenization, pre-training |
| NQ and ES, same period | `definition` | instrument metadata (tick, expiry, `instrument_id`) |
| NQ, 1 day (optional) | `mbp-10` | second check of the L3 book, only if the free 00:00 UTC snapshots are not enough |

#### Level 2: inputs (after phase 4)

| Data | Source | Use |
|---|---|---|
| ZN `trades` (CPI / NFP days) | Databento (optional) | rates reaction at 8:30 |

#### Level 3: later

| Data | Source | Use |
|---|---|---|
| FI-2010 | free | quickly test an architecture on a known benchmark |
| Nasdaq ITCH sample files | free | test L3 tokenization on another market |
| Coinbase L3 (1st of the month) | Tardis, free | compare a crypto L3 with the CME L3 |
| CL, GC | Databento | test whether the tokenizer generalizes |

#### Calendars (free)
BLS (CPI, NFP, times), Federal Reserve (FOMC), CME (sessions, holidays, rolls), tz database. The macro releases of the 14 weeks are in `configs/calendars/macro_releases.yaml`, each one with its official link. The code stops if the week of a session is not in `checked_weeks`. After `run_week.py`, run `scripts/check_macro_releases.py <Sunday>`: the activity must jump at each release.

#### Rejected, and why
| Source | Reason |
|---|---|
| BTC perp (decision of 2026-12-22: not a target, not an input) | taker round trip about 11 bp, against 0.35 to 0.45 bp on NQ, and the free historical book is aggregated every 100 ms, so the order of the events is lost |
| Dukascopy | quotes from one broker, no real volume, no aggressor |
| Hyperliquid | snapshots only, gaps, paid AWS transfer |
| CME DataMine, Kaiko, Amberdata | too expensive at this stage |

### 3.3 Periods

- **Prototype: the same week of MBO for NQ and ES**, from Sunday 2025-02-02 18:00 ET to Friday 2025-02-07 17:00 ET (2025-02-02 23:00 UTC to 2025-02-07 22:00 UTC). Both are downloaded and normalized. The files start at 2025-02-02 00:00 UTC to include the weekly CME book snapshot. Contracts **NQH5** and **ESH5** (March 2025), no roll during the week. The week contains the NFP of Friday 02-07 at 8:30 ET and a Sunday open with a large gap (tariff announcements over the weekend). The whole pipeline is validated on it, for both markets.
- **Prototype extension** (not bought): the rest of February 2025, for NQ and ES (CPI on Wednesday 02-12, holiday on 02-17).
- **Full period: plan B, chosen on 2026-12-22.** Exact price: $226 for the 13 weeks (2026-12-25). Bought in stages with `scripts/download_week.py`: the 9 training weeks and the 2 validation weeks are bought and built (2026-12-26). Left to buy: the final test ($71.72), only before phase 11. 13 spaced weeks, one every 7 weeks, same dates for NQ and ES (the merged stream needs both). Dates, split and rules in the journal. The pipeline is finished on the prototype week first. Estimated price: $7.43 (NQ) + $5.83 (ES) = $13.26 per week. 12 continuous months would be about $690: out of budget. The total budget ($125 of credits + $100) is about 17 weeks, prototype included. Main option: spaced weeks, for example one per month (about $159 for 12 months). It must contain at least one quarterly roll and several regimes.
- **"Continuous" means inside a week.** Between two spaced weeks, the book starts again from a snapshot. The model never sees the gap: a sequence never crosses two sessions.
- **Final test**: the last 6 months of the full period (only the bought weeks), for both markets, never touched before phase 11.

### 3.4 Known pitfalls

**Databento MBO (CME)**: check again in the `mbo` schema docs before writing the parser.
- Actions: `A` add, `C` cancel, `M` modify, `R` clear book, `T` trade, `F` fill, `N` none.
- **Only A, C, M and R change the book. T, F and N do not** (official docs, and checked on our data on 2026-12-22). An execution gives T, then F, then a `C` (size removed) or an `M` (new size). Applying F too would remove the volume twice.
- **Queue priority of an `M`** (CME docs, checked on our data in phase 3): new price or larger size = back of the queue, smaller size = the order keeps its place. **Compare the new size with the size left after the fills of the same event**, not with the size in the book: an iceberg reload often has the same size as before, but it goes to the back. The daily snapshots do not see this mistake, the fills do. The snapshot itself can leave such an iceberg at its old place (3 levels in the weeks of 2025). The fills prove that the snapshot is wrong there: the report counts these levels apart ("Old place"), and we keep our queue.
- **Icebergs**: an `F` can be larger than the visible size, and it can be published after the fills of orders that were behind. The order of the `F` lines is not the order of the queue.
- **Self-match prevention**: an order can be skipped in the queue, then cancelled at the end of the same event. This `C` is not a decision of the trader.
- **Known limit**: when 2 icebergs are reloaded at the same price in the same event, their new order is unknown (Databento does not give CME's priority number). Rare: see `reports/phase3_book_*.md`.
- `N` carries no price and no order, but it often carries `F_LAST`: keep it.
- F volume is larger than T volume. Two reasons: an aggressor already in the book (order modified to cross) gets its own F, and an auction (T with side N) gives a fill to both sides. For volume statistics, use T only.
- The daily snapshot keeps the old `ts_event` and `sequence` of each order. Time checks and sequence checks must skip snapshot messages.
- Auctions also happen in the middle of a session, after a short pause. The book can be crossed before the open and during a pause: this is not a reconstruction error.
- One CME event can produce several messages. The `F_LAST` flag (0x80) marks the last message of an event: **the book is only consistent after `F_LAST`**. Never snapshot the book in the middle of an event.
- Start of file: an initial state is needed. Databento historical MBO contains a **synthetic book snapshot at 00:00 UTC, Monday to Friday only** (checked on 2026-12-22). There is none on Sunday: the initial state then comes from the **CME weekly snapshot**, sent at the start of the weekly session (also flagged `F_SNAPSHOT`). So a week must be requested from Sunday 00:00 UTC. The parser must recognize these snapshot messages and must not treat them as real order adds (neither in the tokenizer nor in statistics).
- Two timestamps: `ts_event` (CME matching engine) and `ts_recv` (received by Databento). For causality between streams, use `ts_recv`.
- Prices are fixed-point integers (scale 1e-9). Convert to ticks at normalization.
- Several messages can have the same timestamp: keep the file order (`sequence` field).
- For trades, the side is the aggressor; `N` = side not determined (for example at the open). Do not invent a side.
- The parent symbol (`NQ.FUT`) includes all months and calendar spreads: much heavier. Request the exact contract (`NQH5`) or the continuous one (`NQ.c.0`) while knowing the roll rule.

**CME in general**
- Quarterly contracts (H, M, U, Z), so there are **rolls**. No price delta across a roll: a sequence, a feature or a label never crosses two sessions. Roll rule: `src/calendars/contracts.py`.
- Session from Sunday 18:00 ET to Friday 17:00 ET, daily break from 17:00 to 18:00 ET. Each session starts with `[SESSION_START]`.
- The break is not empty. Just after 17:00:00 ET, about 1,000 day orders are cancelled at once. From 17:45 ET (17:00 on Sunday), new orders arrive before the open. **Files are cut at 17:30 ET**: the cancels stay with the old session, the early orders go with the new one.
- A session is named after its closing day. The weekend belongs to Monday, so the Sunday CME snapshot is at the start of the Monday file.
- For the next downloads, end the request at 17:30 ET, not 17:00 ET, to get the cancels of the last close.
- CME docs use Chicago time. Convert everything to UTC.
- **Merging NQ and ES**: they come on two different CME channels, so their `sequence` numbers cannot be compared. Merge by `ts_recv`, and keep `event_index` order inside each market. Keep one book per market: an event of one market can arrive in the middle of an event of the other.
- **Who moves first, NQ or ES?** `ts_recv` alone is not enough below a few ms. The delay from CME to Databento is not the same for the two markets (Thursday: more than 2.9 ms for 1% of the NQ messages, 1.4 ms for ES). When the stream changes market, `ts_event` gives the opposite order in 23% of the cases. Any claim about which market moves first must hold with both clocks.
- **Sunday snapshots since 2025-12-07** (Databento issue tracker, read on 2026-12-22): the `F_SNAPSHOT` flag is missing and the queue order is wrong until the Monday 00:00 UTC snapshot. The prototype week is not concerned. Handled at the normalization (2026-12-25): from the date in `configs/known_data_problems.yaml`, a week starts at the snapshot of Monday 00:00 UTC, and everything before is ignored.

### 3.5 Storage

```
data/raw/databento/<dataset>/<schema>/<symbol>/<start>_<end>.dbn.zst   raw, never modified
data/raw/calendars/...
data/interim/   normalized Parquet, partitioned by venue/symbol/session date
data/interim/<venue>/<symbol>/{mbo,book_state,queue_position}/<session date>.parquet
data/interim/CME/NQH5_ESH5/merged/<session date>.parquet   merged NQ + ES stream
data/tokens/CME/NQH5_ESH5/<version>/<session date>.{tokens.npy,times.npy,json}   tokens (phase 7)
data/interim/CME/weeks/<Sunday>/<stage>.json   complete stages of a week
data/vectors/NQH5/<model>/<session date>.{normal,mirror}.{vectors.npy,times.npy,json}   state vectors (phase 9)
```
**One command per week** (2026-12-25): `scripts/run_week.py <Sunday>` goes from the raw files to the tokens and the features, and goes on after a stop. The labels need all the training weeks: `scripts/build_week_labels.py`. The weeks are only in `configs/weeks.yaml`. The contracts, the sessions and the folders come from the date. The settings are in `configs/pipeline.yaml`. The scripts with one config per market (`build_book.py`...) are only for the prototype week: they read a whole contract folder, which can now contain several weeks. In a training config, `tokens_dir` can contain `{contracts}`, and `training_weeks` (Sundays) replaces the list of sessions. `features_dir` and `labels_dir` can contain `{NQ}` or `{ES}`. The rows of one market are never loaded for several days: use `StreamRows` (`src/training/stream_rows.py`).

`data/raw/MANIFEST.csv`: source, dataset, schema, symbol, start, end, size, sha256, estimated cost, download date.

---

## 4. Unified event schema

**L3 events** (main source)
`event_index | ts_event_ns | ts_recv_ns | sequence | venue | symbol | instrument_id | action (A/C/M/R/T/F/N) | side | price_ticks (null for R and N) | size | order_id | flags | is_last_in_event | is_snapshot`
- `event_index`: row number in the raw file, from 0. It is the only safe sort key.
- `flags`: raw Databento flags. `symbol`: exact contract (`NQH5`).
- One file per session: `data/interim/<venue>/<symbol>/mbo/<session date>.parquet`.

**Trades**
`ts_ns | venue | symbol | asset_class | price | size | is_buy_aggressor (bool or null) | trade_id`

**Aggressive orders** (grouped trades, rule corrected on 2026-12-22)
One aggressive order = the `T` messages with the same event **and the same `order_id`**: on a `T`, `order_id` is the one of the aggressor. Do not group by time and side: one event can contain several aggressive orders (the next ones are probably stop orders started by the first one). Keep the trades without a side (auctions) apart. Sweep = an aggressive order filled at 2 prices or more. Fields: `ts_ns | venue | symbol | side | total_size | n_prints | n_levels | first_price | last_price`.

**Book state** (after `F_LAST`, one row per event that changes the 10 visible levels)
`event_index | ts_recv_ns | ofi | bid_added | bid_cancelled | bid_executed | ask_added | ask_cancelled | ask_executed | bid_price_k | bid_size_k | bid_count_k | ask_price_k | ask_size_k | ask_count_k` (k = 0 to 9)
- `event_index`: last message of the event. State at any event = last row at or before it. The state is known only at this `ts_recv_ns`: for a feature, use the row BEFORE the event to predict.
- `*_count` = number of orders at the level: information that only L3 gives. Missing level: 0, 0, 0.
- Volumes: visible levels only. `cancelled` does not contain the executions.

**Queue position** (one row per message A, C, M, F)
`event_index | distance_ticks | orders_ahead | contracts_ahead`
- Read in the book BEFORE the event. -1 = the order was not in the book yet.
- For an `M`, `distance_ticks` is the OLD place of the order.

**Merged stream** (NQ + ES, all the real messages of a session, no snapshot)
`ts_recv_ns | symbol | event_index | ts_event_ns | action | side | price_ticks | size | order_id | is_last_in_event | distance_ticks | new_distance_ticks | orders_ahead | contracts_ahead | nq_state_row | es_state_row`
- Sorted by `ts_recv_ns`. Same time in both markets: NQ first. `event_index` is unique only with `symbol`.
- `nq_state_row`, `es_state_row`: row number (from 0) in the `book_state` file of the same session. -1 = no state yet in this session.
- Pointer to the same market: last state before the start of the current event. Pointer to the other market: last state with a strictly smaller `ts_recv_ns`. Never the event in progress.
- `new_distance_ticks`: for an `M` only, distance of the NEW price to the best price before the event. Null for the other actions.
- The sha256 of the `book_state` files is in the metadata. Call `verify_state_files` (`src/events/merged_file.py`) before using the pointers. If `book_state` is written again, run the merge again.

**Labels** (phase 5, one row per decision, horizon and barrier width, one decision per second)
`decision_ts_ns | horizon_seconds | barrier_multiple | mid_ticks | spread_ticks | expected_move_ticks | barrier_ticks | label (1 up, -1 down, 0 neither) | exit_ts_ns | exit_move_ticks | exit_spread_ticks | end_move_ticks | future_volatility_ticks`
- File: `data/interim/<venue>/<symbol>/labels/<session date>.parquet`.
- A feature can only use messages with `ts_recv_ns` <= `decision_ts_ns`. Every column after `barrier_ticks` comes from the future.
- Taker cost = (`spread_ticks` + `exit_spread_ticks`) / 2 + commission. The commission is not in the file.
- `labels_v2/`: training and validation weeks, shape of the day fitted on the 9 training weeks (`configs/labels/day_shape_v2.json`). A folder that ends with `_draft` is only a test.
- `labels_round1/`: NQ labels of phase 6, round 1. Their shape of the day does not use the validation day. Never mix the two folders.

**Features** (phase 6, one row per second)
`decision_ts_ns | mid_ticks | minutes_since_open | minutes_to_release | minutes_since_release | spread_ticks | own_* | other_*`
- File: `data/interim/<venue>/<target symbol>/features/<session date>.parquet`. own = target market, other = the other one.
- `fast` = time of the last 2048 messages of the target. A number at the end of a name = seconds of past.
- `mid_ticks` is never a feature. Use `src/features/feature_sets.py` to add the barrier and to build the 5 versions.

**Tokens** (phase 7, one row per message of the merged stream)
- `tokens.npy`: uint8, one column per field, order in `src/tokenizer/fields.py`. `times.npy`: `ts_recv_ns`. The first token is `[SESSION_START]`, so token `i` is row `i - 1` of the merged file.
- Always open them with `open_session` (`src/tokenizer/token_file.py`): it checks the vocabulary. NQ alone = `find_market_rows`, with `market_gap_ns` and never `gap_ns`.

**State vectors** (phase 9, one row per decision, 256 columns)
- State of the frozen transformer after the last NQ message with `ts_recv_ns` <= `decision_ts_ns`. Read them with `read_vectors` (`src/training/vector_file.py`). `mirror` = up and down exchanged, for the training days only.
- `nq_round1`, `nq_round2` and `untrained` are three different models: never compare or mix their vectors.

**Calendar events**
`ts_ns | type (CPI, NFP, FOMC, open, close, roll, holiday) | details`

---

## 5. The tokenizer (concept reminder)

- **Tokenizing** = turning each event into discrete IDs from a finite vocabulary, each ID having a learned embedding.
- **Factorized tokens**: one embedding table per field, vectors summed.
- Fields to predict: market, action, side, distance, new distance (M), size, time (`gap_ns` for NQ + ES, `market_gap_ns` for one market alone: never both in one model).
- Details of the message, read but not predicted: time since the last message of the same order, orders ahead, change of size (M), end of event.
- Context: spread, best bid size, best ask size, imbalance of levels 1 to 5, mid move, time of day (30 min, New York).
- **The book of a token is the one AFTER its message** (decision of 2026-12-23): it is known when the message arrives. In the middle of an event, it stays the book before the event. The distances are measured from the best price BEFORE the event.
- In every field: 0 = `[PAD]`, 1 = no value. The vocabulary is in `configs/tokenizer/vocabulary_<version>.json`.
- Special tokens: `[SESSION_START]`, `[PAD]`. `[GAP]` and `[ROLL]` have a number, but they are not used: a sequence never crosses two sessions (decision of 2026-12-25). No `[MACRO_EVENT]` (decision of 2026-12-25): 4 releases in the training weeks are too few to learn it. The calendar is a feature given at the decision. Version 2 of the vocabulary: `scripts/fit_vocabulary.py`, computed once on the 9 training weeks.
- Prices are always **relative** (in ticks), never absolute.
- Predicting the next token = one **classification** per field (cross-entropy).

---

## 6. Repo tree

```
event-lob-ml/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── .env                         DATABENTO_API_KEY (not in git)
├── configs/
│   ├── universe.yaml            targets
│   ├── periods.yaml             prototype, full period, final test
│   └── downloads/               one config per download
├── data/                        (not in git)
├── scripts/                     command line entry points
├── src/
│   ├── ingestion/               one module per source
│   ├── normalization/           raw -> unified schema
│   ├── book/                    L3 reconstruction, validation, OFI
│   ├── events/                  aggressor grouping, stream merging
│   ├── pipeline/                one week, from the raw files to the tokens
│   ├── calendars/               sessions, macro, rolls, time zones
│   ├── eda/                     exploratory statistics (phase 4)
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

### Phase 1: Prototype download (1 week of NQ and ES)
- Databento sign-up (with my approval), key in `.env`.
- Resumable script (batch jobs, paid once): estimate (`get_cost`, `get_billable_size`, `get_record_count`), confirmation, download, sha256, line in `MANIFEST.csv`.
- Files: NQH5 and ESH5, `mbo` + `definition` for the week. `mbp-10` is optional (see phase 3).
- **Done when**: files are present, MANIFEST is complete, real cost written in the journal, price extrapolated for 1 month and for the full period.

### Phase 2: Normalization
- DBN → Parquet with the unified L3 schema, prices in ticks, timestamps in UTC ns.
- One file per CME session (18:00 to 17:00 ET, cut at 17:30 ET), not per UTC day: midnight UTC falls in the middle of a session.
- Keep the file order with an `event_index` column. Mark snapshot messages with `is_snapshot`, do not delete them.
- Read in chunks, never the whole file in memory.
- Checks: increasing `sequence`, no duplicates, positive prices and sizes, plausible number of messages per hour, traded volume compared with the official CME volume for the week.
- **Done when**: quality report per session.

### Phase 3: L3 book reconstruction and validation
- Order-by-order book: `order_id → (side, price, size)` dictionary + price levels with a FIFO queue.
- Apply actions A/C/M/R only (T, F and N do not change the book), snapshot only after `F_LAST`.
- Checks: never a crossed book while the market trades continuously (not before the open, not during a pause), trades at the best price or beyond, **equality with the free 00:00 UTC snapshots**, order by order (5 per week). Buy one day of `mbp-10` only if this is not enough.
- OFI (Cont, Kukanov, Stoikov 2014), net adds and cancels, queue position.
- Extra check: FIFO test on every fill (an order is never served before the orders ahead). It is stronger than the snapshots.
- **Done when**: unit tests are green + figure of a reconstructed book around the NFP.

### Phase 4: Exploratory statistics
1. Distribution of the absolute move at 10 s, 1, 5, 15, 60 min, in ticks, for each of the 6 parts of the day (cut at 3:00, 8:30, 9:30, 10:30 and 16:00 ET). From which horizon does the typical move clearly exceed the cost of 0.75 to 1 pt? Use the real spread, not a constant.
2. Volatility and message count per minute of the day (New York time).
3. Size and frequency of sweeps, order lifetime, cancel rate.
- Order of work: description, moves and costs, activity, orders and sweeps (all done), then the conclusions and the choice of the weeks to buy.
- No lead-lag measure (decision of 2026-12-22, before any result). It is not an input of the model, and a few ms matter little at 10 s to 15 min. The useful question moves to phase 6.
- The parts of the day are only used to present the statistics. The model is trained on the whole session.
- **Done when**: `reports/phase4_eda.md`. **This is where we decide the full period and which inputs to buy.**

### Phase 5: Labels
- Triple barrier at 10 s, 30 s (NQ only), 1, 5 and 15 min. No trading label for ES at 10 s. Barriers scale with the horizon and past volatility (see section 1), and are compared with costs. Future realized volatility, US open subset, purging and embargo.
- **Done when**: label distribution and anti-lookahead check.

### Phase 6: Baseline
- Features: OFI, flow imbalance, spread, book imbalance, number of orders per level, realized volatility, time, recent returns of the other market.
- Logistic regression, LightGBM.
- Barrier width 0.75. Two rounds of train / validation / test. Main test: NQ, 1 min, 09:30-16:00. The rules are fixed in the journal (2026-12-23), before any result.
- NQ first, at 1 min and 10 s, with ES as a source of information. 5 versions of the features (0 to 4). ES as a target and the other horizons come later.
- Context test, before building the transformer: LightGBM with features of the last 2048 messages only (A), then with the slow past too, 10 s to 30 min (B). Same test set. If B is clearly better at 5 min, the short context misses information.
- Cross-market test: LightGBM with and without the features of the other market, for NQ and for ES, at each horizon, same test set. Does the past of one market help to predict the other, beyond its own past? A negative result is a warning, not a proof: the transformer may find more complex links.
- Evaluation: AUC, and above all **mean gain after costs of the top 1%, 2%, 5% of confidence**, walk-forward.
- **Done when**: reference table.

### Phase 7: Tokenizer
- One token per message of the merged NQ + ES stream + summarized book state. NQ alone = the NQ rows of the same files.
- Buckets fitted on the training set, saved and versioned.
- **Done when**: vocabulary statistics, unit tests.

### Phase 8: Self-supervised pre-training
- Causal decoder transformer, 2 to 10 M parameters.
- **Context**: the last 2048 messages, one token each (done, NQ alone). **Summaries of the older past: built** (2026-12-28, `src/models/past_summaries.py`). Their help against 2048 messages alone is not proven (+0.33 point at 10 s). 40 blocks of each size 16, 32, 64, 128, 256 and 512 messages, one learned vector per block: 240 summaries, about 1 min 15 to 2 min 15 of past at 09:30-16:00. One shape only is tested, on the new weeks, with the success rule of phase 9.
- Extensions, only later: local attention, model with a memory (Mamba type), removing the orders far from the price. Details in the journal (2026-12-22).
- **On the 9 training weeks** (rules of 2026-12-25, step 7): 2 passes, then 4 passes with the same seed. 4 are kept only if they win at least 0.05 bit on the 10 validation days. Same number of passes for all the models. **Result (2026-12-27): 2 passes are kept** (4 passes win 0.045 bit). Model: `data/checkpoints/weeks/nq_2passes`. Configs: `configs/training/weeks_nq_*.yaml`.
- One head per field, loss = sum of cross-entropies.
- Optional: validate the architecture on FI-2010.
- **Done when**: it beats the trivial baselines (marginal frequency, "same token as the previous one").

### Phase 9: Probing and fine-tuning
- **Done on the prototype week (2026-12-25), for NQ.** Frozen transformer, NQ + ES (one seed) and fine-tuning do not beat the logistic regression version 3. The pre-training helps at 10 s against random weights. The direction is not predicted. Details in the journal.
- **Success rule, kept for the next tests**: at least 1 point of skill, interval that excludes 0, positive in each round.
- No other model is tried on this week: its two test days have been read too many times.
- **On the 13 weeks**: main test at 10 s, 09:30-16:00, second test at 1 min. Probing, fine-tuning, summaries, then the test of ES (A: 2048 NQ messages, B: 2048 merged, C: 3650 merged, 3 seeds, main comparison C against A).
- **New order (2026-12-26)**: first the same-day learning test (phase 10, in bits), then phase 9. New way to answer, idea of Alexandre: write the future like an LLM, one word = one price step (a quarter of the barrier, up or down, with its time), compared with the direct answer (up, down, neither). Each word also says how far the price went past the line of the step, and "not finished before the horizon" is an answer (approved on 2026-12-27). **Same-day test done (2026-12-27): success**, today against the day before +0.178 bit on 4 days of June. Nothing about the price yet. **Transformer that reads the 10 levels of the book** (2026-12-28): it wins 0.041 bit and 0.05 were needed, so `nq_2passes` stays the reference. Model: `data/checkpoints/weeks/nq_book_2passes`, files in `data/books/`. **Plan of phase 9 approved (2026-12-28)**: references, then the transformer with 2048 messages, then with the 240 summaries. One command: `scripts/run_price_weeks.py`. **Results (2026-12-29)**: at 10 s, the transformer with summaries wins 0.85 point against the best reference and 1 was needed. At 1 min it wins 1.09, so the rule is reached, but it is not confirmed (one seed, no placebo). The direction is still not predicted, and no trade rule earns money. **Same-day learning on the price (2026-12-29): the rule is not reached.** The frozen transformer corrected by two numbers (level of the volatility) is better than the one that learns during the week. Every model must now be compared with a corrected reference (`src/evaluation/recalibration.py`). A success on the weeks of April and June is provisional until the final test. **Price steps (2026-12-31): the rule is not reached** (+0.20 point at 10 s, 1 was needed), so the direct answer stays. The direction is still not predicted. The time of a step is written as a share of the time that is left, not of the horizon.

### Phase 10: Continual learning (thesis)
- **First on the prototype week, to test the code and the method only** (plan approved on 2026-12-25). Step 1: trained on Monday and Tuesday, updated on Wednesday, measured on Thursday, used to choose the settings. Step 2: trained on Monday to Wednesday, updated on Thursday, measured on Friday, with the same settings. Main measure: bits per message. Methods: frozen, naive, replay, full retraining, and a control trained longer on the old days only (adaptation = naive against this control). No measure on the price this week. Rules in the journal (2026-12-25).
- **Done on the prototype week (2026-12-25).** The code and the method work. On two days: naive learns the new day but forgets, replay almost does not forget and gets about two thirds of the gain of the full retraining for 16% of its minutes. Not separated yet: "new" days from "recent" days. A difference below 0.003 bit means nothing (bfloat16). Lessons for the 13 weeks in the journal.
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
- Assuming a spread of 1 tick on NQ.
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
