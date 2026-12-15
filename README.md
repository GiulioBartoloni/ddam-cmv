# Persuasion and hostility on r/changemyview (DDAM 2026/27)

PySpark pipeline for the DDAM group project at the University of Pisa. It reads the Webis-CMV-20 threads, builds cleaned and labelled tables, and writes one dataset per analysis.

## Setup
1. Install Java 21 (Spark 4.3 does not run on Java 27) and [uv](https://docs.astral.sh/uv/).
2. `uv sync` installs Python 3.14, PySpark 4.3.0, Spark NLP 7.0.1, matplotlib, pandas and pytest into `.venv`.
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

The U1, Q1 and Q2 figures are saved twice: with a cream background for the slides, and with a white background in a `report/` folder next to them (for example `data/u1/figures/report/`).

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

Q3 (hedging and certainty in the OP's wording) uses the cleaned post text from `u1/posts`, the delta label from `openness/posts`, the committed topic map and the hedges and boosters of Hyland (2005, *Metadiscourse*, appendix) in `config/hyland_lexicon.csv`. Embeddings and the clustering grid are not needed:
```bash
uv run --env-file .env python scripts/q3_certainty.py  # data/parquet/q3/posts and data/q3/*.csv: lexicon_terms, lexicon_summary, delta_by_group, style_gap, delta_by_year, glm
uv run --env-file .env python scripts/q3_check.py      # optional: prints checks on the three styles (who is in each group)
uv run --env-file .env python scripts/q3_tables.py     # data/q3/report_tables.md; no Spark
uv run --env-file .env python scripts/q3_figures.py    # data/q3/figures/1_style_gap.png to 4_by_year.png (transparent background); no Spark
```

The supervised task (S1: does a comment sub-thread lead to a delta, a Rule-2 removal or neither, from its first k = 3 comments) runs on the cleaned comments. `sup_model.py` also reads Q3's `data/q3/lexicon_terms.csv`, so run Q3 first. These five scripts start their own Spark session (6 GB driver memory) and always read and write under `data/`, so `CMV_DRIVER_MEMORY` and `CMV_DATA_DIR` from `.env` do not apply to them:
```bash
uv run --env-file .env python scripts/sup_target_check.py    # compares prefix lengths k = 1 to 10; data/supervised/sup_target_check.txt
uv run --env-file .env python scripts/sup_build_features.py  # sub-threads and features for k = 3; data/parquet/supervised/subthreads_k3 and data/supervised/sup_features_check.txt
uv run --env-file .env python scripts/sup_model.py           # train 2013-2015, tune on 2016, test on 2017; data/supervised/sup_results.txt and .csv
uv run --env-file .env python scripts/sup_model.py 1.0 data/q3/lexicon_terms.csv 70   # same with seed 70; sup_results_s70.*
uv run --env-file .env python scripts/sup_model.py 1.0 data/q3/lexicon_terms.csv 123  # same with seed 123; sup_results_s123.*
uv run --env-file .env python scripts/sup_tables.py          # data/supervised/figures/fig_sup_*.png (transparent background); no Spark
```

`sup_model.py` takes three optional arguments: `SAMPLE` (a fraction of the table, for a quick run, default 1.0), the lexicon path (default `data/q3/lexicon_terms.csv`) and `SEED` (default 42). A sample below 1 writes `sup_results_quick.*`, and a seed other than 42 writes `sup_results_s<seed>.*`. Our results use seeds 42, 70 and 123, which is why the block above runs the model three times. `sup_tables.py` draws the seed comparison (`fig_sup_seeds.png`) only when results for more than one seed exist. The k-sweep figure uses the numbers printed by `sup_target_check.py`, copied into the script. `sup_figures.py` draws the same figures with an opaque background.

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
| `config/u1_post_topic.csv` | 50,585 | Q1, Q3 (post to cluster and broad topic, committed) |
| `data/q1/topic_year_rates.csv` | 60 | Q1 topic delta rates, 2013–2017 |
| `data/q1/topic_year_transitions.csv` | 48 | Q1 year-to-year topic-share and delta-rate changes |
| `data/u1/cluster_sizes.csv` | 35 | U1 figures (posts per cluster, all years) |
| `data/q2/per_event.csv`, `per_topic.csv`, `per_topic_all_events.csv` | 39, 7, 7 | Q2 (per event with a spike flag; per topic on the spiking events; per topic on all events) |
| `data/q2/weekly.csv` | 657 | Q2 figures (topic and control posts per week around each event) |
| `data/parquet/q3/posts` | 37,955 | Q3 (hedge and certainty counts, rates and style per post) |
| `data/q3/*.csv` | | Q3 (delta rate by style, level and year; style gaps; adjusted logistic model; lexicon matches) |
| `data/parquet/supervised/subthreads_k3` | 232,111 | S1 (one row per comment sub-thread with its first 3 comments, features and class) |
| `data/supervised/sup_results.csv` | | S1 (validation and test metrics per data version and model) |

## Tests
`uv run --env-file .env pytest` runs every test on a small hand-written fixture (`tests/fixtures/threads.jsonl`). The two Spark NLP tests are skipped by default; run them on their own with `uv run --env-file .env pytest -m sparknlp`.
