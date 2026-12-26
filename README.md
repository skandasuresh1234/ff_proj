# Sleeper Dynasty Trade Tree Tracker

Command-line application that retrieves a dynasty fantasy football league's entire history from [Sleeper](https://sleeper.com) and reconstructs all historical trade trees.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Quick Start

```bash
# 1. Sync the full league history (fetches from Sleeper API, caches locally)
python -m sleeper_trades sync

# 2. List all historical trades
python -m sleeper_trades trades

# 3. Filter trades by manager, player, or season
python -m sleeper_trades trades --manager KEJUP
python -m sleeper_trades trades --player "Rashee Rice"
python -m sleeper_trades trades --season 2025

# 4. Generate a trade tree for a specific transaction
python -m sleeper_trades tree <transaction_id>

# 5. Show both sides of a trade
python -m sleeper_trades tree <transaction_id> --both-sides

# 6. Trace the ownership history of a draft pick
python -m sleeper_trades trace-pick 2026 1 4   # season round original_roster_id

# 7. List remaining assets from a trade
python -m sleeper_trades remaining <transaction_id>

# 8. Export as JSON
python -m sleeper_trades export -o full_graph.json
python -m sleeper_trades export --transaction-id <id> -o trade.json

# 9. List franchises
python -m sleeper_trades franchises
```

All commands accept `--json` for structured JSON output where applicable.

## Options

| Flag | Description |
|------|-------------|
| `--league-id` | Sleeper league ID (default: `1312920712398254080`) |
| `--data-dir` | Local data/cache directory (default: `data`) |
| `--force` | (sync only) Bypass cache and re-fetch everything |

## Project Structure

```
sleeper_trades/
  __init__.py       # Package init
  __main__.py       # Entry point (python -m sleeper_trades)
  api.py            # Sleeper API client with disk caching
  models.py         # Data models (dataclasses)
  ingest.py         # Data ingestion & normalization
  resolver.py       # Draft pick resolution
  engine.py         # Trade tree DAG construction (NetworkX)
  formatters.py     # Text & JSON output formatters
  cli.py            # argparse CLI
```

## Data Storage

- `data/cache/` — Raw JSON API responses (one file per endpoint call)
- `data/snapshot.json` — Summary of synced seasons and franchises

Cached data is used automatically on subsequent runs. Use `sync --force` to refresh.

## Dependencies

- `requests` — HTTP client
- `networkx` — Directed acyclic graph construction
- `pydantic` — Available for data validation (models use dataclasses)
