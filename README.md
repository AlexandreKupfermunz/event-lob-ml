# event-lob-ml

Research: a transformer pre-trained to predict the next event of the NQ (CME) L3 order book,
with BTC perp and ES as input streams. No real trading.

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

# 4. Check
uv run python scripts/check_environment.py
uv run pytest
```

## Tree

```
configs/    universe (markets) and periods, in YAML
data/       raw (immutable), interim (Parquet), tokens  -- not in git
src/        one subfolder per pipeline step
scripts/    command line entry points
tests/      unit tests
reports/    JOURNAL.md and figures
```
