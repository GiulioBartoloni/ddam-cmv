# Persuasion and hostility on r/changemyview (DDAM 2026/27)

PySpark pipeline for the DDAM group project at the University of Pisa. It reads the Webis-CMV-20 threads, builds cleaned and labelled tables, and writes one dataset per analysis.

## Setup
1. Install Java 21 (Spark 4.3 does not run on Java 27) and [uv](https://docs.astral.sh/uv/).
2. `uv sync` installs Python 3.14, PySpark 4.3.0 and pytest into `.venv`.
3. `cp .env.example .env`, then set `JAVA_HOME`, and the driver memory for your machine.

Every command runs as `uv run --env-file .env ...`.

## Data
Download `threads.jsonl.bz2` from Zenodo record [3778298](https://zenodo.org/records/3778298) (Webis-CMV-20, CC BY 4.0) into `data/raw/`. Everything the pipeline writes goes under `data/` (or `CMV_DATA_DIR`), which git ignores.

## Run order
```bash
uv run --env-file .env python scripts/01_flatten.py   # raw -> data/parquet/flat/{posts,comments}
uv run --env-file .env python scripts/02_clean.py     # flat -> data/parquet/clean/{posts,comments} + review lists
uv run --env-file .env python scripts/03_split.py     # clean -> analysis datasets + data/quality/checks.csv
```

After stage 2, two lists in `data/quality/` are reviewed by hand: `announcement_candidates.csv` and `repeat_award_threads.csv`. Confirmed rows go into `config/exclusions.csv` (`post_id,reason,note`, with reason `announcement` or `joke_deltas`), and stages 2 and 3 are run again.

| Output | Rows (full data) | Used by |
|---|---|---|
| `data/parquet/u1/posts` | 50,855 | topic clustering |
| `data/parquet/openness/posts` | 38,212 | delta rates |
| `data/parquet/hostility/posts` | 50,855 | Rule-2 rates |
| `data/parquet/hostility/rule2_events` | 10,984 | Rule-2 rates |

## Tests
`uv run --env-file .env pytest` runs every test on a small hand-written fixture (`tests/fixtures/threads.jsonl`).
