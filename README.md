# event-lob-ml

Research: a transformer pre-trained to predict the next event of the NQ and ES (CME) L3 order books.
No real trading.

The full project frame is in `CLAUDE.md`. Progress is tracked in `reports/JOURNAL.md`.

## Setup (Mac, Apple Silicon)

```bash
# 1. Install uv (Python manager) if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. LightGBM needs OpenMP on macOS
brew install libomp

# 3. Create the Python 3.12 environment and install the dependencies
cd event-lob-ml
uv python install 3.12
uv sync --extra data

# 4. Create a .env file (never committed) with this line:
#    DATABENTO_API_KEY=your_key

# 5. Check
uv run python scripts/check_environment.py
uv run pytest
```

## Normalize the prototype week (phase 2)

```bash
uv run --extra data python scripts/normalize_databento.py configs/normalization/nq_prototype_week.yaml
```

## Rebuild and check the L3 book (phase 3)

```bash
uv run python scripts/build_book.py configs/book/nq_prototype_week.yaml
uv run python scripts/build_book.py configs/book/es_prototype_week.yaml
uv run python scripts/plot_book.py configs/book/nq_nfp_figure.yaml
```

Add `--write-states` to `build_book.py` to write the book states and the queue positions
(about 1.1 GB for NQ and 0.6 GB for ES).

## Merge NQ and ES into one stream

```bash
uv run python scripts/merge_streams.py configs/events/nq_es_prototype_week.yaml
```

It needs the book states of both markets. It writes about 2.1 GB.

## Exploratory statistics (phase 4)

```bash
uv run python scripts/run_eda.py configs/eda/nq_es_prototype_week.yaml
```

It needs the merged stream. It writes `reports/phase4_eda.md` and its figures.

## Pre-train the transformer (phase 8)

```bash
uv run python scripts/measure_references.py configs/training/references.yaml
uv run python scripts/check_memory.py configs/training/pretraining.yaml
caffeinate -i uv run python scripts/pretrain.py configs/training/pretraining.yaml small
uv run python scripts/report_pretraining.py configs/training/pretraining.yaml
```

It needs the tokens (`scripts/build_tokens.py`). Run the same `pretrain.py` command again to go on after a stop.

## Probe the frozen transformer (phase 9)

```bash
caffeinate -i uv run python scripts/extract_vectors.py configs/training/state_vectors.yaml
caffeinate -i uv run python scripts/run_probing.py configs/models/nq_probing.yaml
```

The first command writes about 1.9 GB of vectors with PyTorch. The second one fits the regressions, without PyTorch.
Run the same command again to go on after a stop.

The other seeds and the NQ + ES model, on round 1:

```bash
caffeinate -i uv run python scripts/extract_vectors.py configs/training/state_vectors_seeds.yaml
caffeinate -i uv run python scripts/run_probing_seeds.py configs/models/nq_probing_seeds.yaml
```

## Fine-tune the transformer on the barriers (phase 9)

```bash
caffeinate -i uv run python scripts/run_finetuning.py configs/training/finetuning.yaml
uv run python scripts/report_finetuning.py configs/models/nq_finetuning_report.yaml
```

The first command trains the fine-tuned model, then its control from random weights, on the two rounds. The report can
be written before the control is finished.

## Tree

```
configs/    universe (markets) and periods, in YAML
data/       raw (immutable), interim (Parquet), tokens  -- not in git
src/        one subfolder per pipeline step
scripts/    command line entry points
tests/      unit tests
reports/    JOURNAL.md and figures
```
