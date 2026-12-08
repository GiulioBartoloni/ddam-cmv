# Persuasion and hostility on r/changemyview (DDAM 2026/27)

PySpark pipeline for the DDAM group project at the University of Pisa. It reads the Webis-CMV-20 threads, builds cleaned and labelled tables, and writes one dataset per analysis.

## Setup
1. Install Java 21 (Spark 4.3 does not run on Java 27) and [uv](https://docs.astral.sh/uv/).
2. `uv sync` installs Python 3.14, PySpark 4.3.0, Spark NLP 7.0.1 and pytest into `.venv`.
3. `cp .env.example .env`, then set `JAVA_HOME`, and the driver memory for your machine.

Every command runs as `uv run --env-file .env ...`. The first Spark NLP run (the embeddings, or `pytest -m sparknlp`) downloads its JARs from Maven Central and the `bge_small_en_v1.5` model from John Snow Labs, about 1.4 GB in all, cached in `data/sparknlp/`.

## Data
Download `threads.jsonl.bz2` from Zenodo record [3778298](https://zenodo.org/records/3778298) (Webis-CMV-20, CC BY 4.0) into `data/raw/`. Everything the pipeline writes goes under `data/` (or `CMV_DATA_DIR`), which git ignores.

## Run order
```bash
uv run --env-file .env python scripts/01_flatten.py   # raw -> data/parquet/flat/{posts,comments}
uv run --env-file .env python scripts/02_clean.py     # flat -> data/parquet/clean/{posts,comments} + review lists
uv run --env-file .env python scripts/03_split.py     # clean -> analysis datasets + data/quality/checks.csv
```

After stage 2, two lists in `data/quality/` are reviewed by hand: `announcement_candidates.csv` and `repeat_award_threads.csv`. Confirmed rows go into `config/exclusions.csv` (`post_id,reason,note`, with reason `announcement` or `joke_deltas`), and stages 2 and 3 are run again.

Topic clustering (U1) then runs on `u1/posts`:
```bash
CMV_DRIVER_MEMORY=6g uv run --env-file .env python scripts/u1_embed.py   # BGE embeddings, about 75 min; rerun to resume
uv run --env-file .env python scripts/u1_grid.py        # K-means and bisecting K-means, k 15-50, 3 seeds; data/u1/grid.csv
uv run --env-file .env python scripts/u1_assign.py      # labels every post with the committed model in config/u1_model/
uv run --env-file .env python scripts/u1_describe.py    # data/u1/cluster_sheet.md
uv run --env-file .env python scripts/u1_baselines.py   # random partition, TF-IDF K-means and bisecting at k 35 (needs the grid); data/u1/baselines.csv
uv run --env-file .env python scripts/u1_group.py       # broad topics from config/u1_topics.csv
uv run --env-file .env python scripts/u1_figures.py     # data/u1/figures/1_topic_map.png to 3_election_check.png; no Spark, needs the grid and baselines
```

Q1 topic delta trends use the committed U1 post-to-topic map and the openness dataset; embeddings and the clustering grid are not needed:
```bash
uv run --env-file .env python scripts/q1_delta_trends.py  # data/q1/topic_year_rates.csv, topic_year_transitions.csv, and figures
```
The rates table contains topic-by-year delta rates and changes against the yearly average, previous year, and 2013 baseline. The transitions table and figures cover yearly topic-share changes, delta-rate changes, and topic rankings.

Q2 (topics in the news) then runs on the U1 topics and the event list in `config/q2_events.csv`. The U1 and Q2 figures use the IBM Plex Sans font in `config/fonts/` (SIL Open Font License, `OFL.txt`):
```bash
uv run --env-file .env python scripts/q2_events.py     # data/q2/per_event.csv, per_topic*.csv, weekly.csv; under a minute
uv run --env-file .env python scripts/q2_figures.py    # data/q2/figures/1_main_result.png to 4_topic_share.png; no Spark, a few seconds
```

`u1_embed.py` skips years already written. If you rerun the data pipeline after changing the cleaning, delete `data/parquet/u1/embeddings` first.

The grid is needed only to redo the choice of model and for the baselines. To get our cluster numbers, run `u1_assign.py` without arguments after the embeddings: it uses the committed model in `config/u1_model/` (K-means, k = 35, seed 2). `u1_grid.py` prints the rule's first choice, seed 3 of the same k; its cluster sheet had two clusters of mostly title-only posts, so the rule's last step moved to the next seed by cost, seed 2. `u1_assign.py --from-grid RUN` replaces the committed model with a run from your own grid. A run of your own can number the clusters differently, even with the same k and seed, so `config/u1_topics.csv` no longer matches it; `git restore config/u1_model` brings ours back.

| Output | Rows (full data) | Used by |
|---|---|---|
| `data/parquet/u1/posts` | 50,585 | topic clustering |
| `data/parquet/openness/posts` | 37,955 | delta rates |
| `data/parquet/hostility/posts` | 50,585 | Rule-2 rates |
| `data/parquet/hostility/rule2_events` | 10,972 | Rule-2 rates |
| `data/parquet/u1/embeddings` | 50,585 | topic clustering |
| `data/parquet/u1/post_cluster` | 50,585 | Q2 (35 clusters) |
| `data/parquet/u1/post_topic` | 50,585 | Q2 (12 broad topics) |
| `config/u1_post_topic.csv` | 50,585 | Q1, S7 (post to cluster and broad topic, committed) |
| `data/q1/topic_year_rates.csv` | 60 | Q1 topic delta rates, 2013–2017 |
| `data/q1/topic_year_transitions.csv` | 48 | Q1 year-to-year topic-share and delta-rate changes |
| `data/u1/cluster_sizes.csv` | 35 | U1 figures (posts per cluster, all years) |
| `data/q2/per_event.csv`, `per_topic.csv`, `per_topic_all_events.csv` | 39, 7, 7 | Q2 (per event with a spike flag; per topic on the spiking events; per topic on all events) |
| `data/q2/weekly.csv` | 657 | Q2 figures (topic and control posts per week around each event) |

## Tests
`uv run --env-file .env pytest` runs every test on a small hand-written fixture (`tests/fixtures/threads.jsonl`). The two Spark NLP tests are skipped by default; run them on their own with `uv run --env-file .env pytest -m sparknlp`.
