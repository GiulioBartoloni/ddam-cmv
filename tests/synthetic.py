import csv
import os
from datetime import datetime, timedelta

import numpy as np

FILLER = ("the people because government system society right wrong country law money policy school children family health work "
          "life world time public rules cost price tax city state group").split()  # no word of Hyland's lists
#planted words, all of them in Hyland's lists
HEDGES = ["maybe", "perhaps", "probably", "apparently", "presumably", "roughly", "plausibly", "fairly", "relatively", "largely",
          "somewhat", "typically", "essentially", "frequently", "broadly", "approximately", "possibly", "unlikely", "mostly", "mainly",
          "generally", "doubtful", "uncertain"]
ABSOLUTES = ["always", "never", "obviously", "certainly", "definitely", "undoubtedly", "undeniably", "evidently", "indisputably",
             "decidedly", "doubtless", "conclusively", "incontestably", "indeed", "truly", "surely", "evident", "obvious"]
TOPICS = ["Politics", "Gender", "Religion", "Economy", "Crime"]


def make_posts(n: int = 4000, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        year = int(rng.choice([2013, 2014, 2015, 2016, 2017], p=[0.1, 0.2, 0.25, 0.3, 0.15]))
        title_only = bool(rng.random() < 0.08)
        n_words = int(rng.integers(5, 25)) if title_only else int(rng.integers(60, 400))
        n_h, n_a = int(rng.poisson(n_words / 80)), int(rng.poisson(n_words / 120))
        words = list(rng.choice(FILLER, n_words))
        for term in [str(rng.choice(HEDGES)) for _ in range(n_h)] + [str(rng.choice(ABSOLUTES)) for _ in range(n_a)]:
            words.insert(int(rng.integers(0, len(words) + 1)), term)
        topic = str(rng.choice(TOPICS))
        logit = -1.0 + 0.4 * (100 * n_h / n_words) - 0.4 * (100 * n_a / n_words) - 0.5 * title_only + 0.3 * (topic == "Politics") + rng.normal(0, 0.3)
        delta = bool(rng.random() < 1 / (1 + np.exp(-logit)))
        created = datetime(year, 1, 1) + timedelta(days=int(rng.integers(0, 364)), hours=int(rng.integers(0, 24)))
        rows.append({"post_id": f"t3_{i:05d}", "created_at": created, "year": year, "title_only": title_only,
                     "post_text": "Title of the post\n" + " ".join(words), "op_delta": delta, "topic": topic,
                     "n_comments": int(rng.integers(1, 40)), "was_edited": bool(delta and rng.random() < 0.6)})
    return rows


def write_tables(spark, rows: list[dict], data_dir: str, config_dir: str) -> None:
    # The same three tables that 03_split.py and u1_group.py write, with the same column order
    u1 = [(r["post_id"], r["created_at"], r["year"], "test" if r["year"] == 2017 else "train", r["title_only"], False, r["post_text"])
          for r in rows]
    spark.createDataFrame(u1, "post_id string, created_at timestamp, year int, split string, title_only boolean, "
                              "election_flair boolean, post_text string").write.mode("overwrite").parquet(os.path.join(data_dir, "parquet", "u1", "posts"))
    opn = [(r["post_id"], r["created_at"], r["year"], "test" if r["year"] == 2017 else "train", r["op_delta"], r["op_delta"], False,
            r["n_comments"], r["title_only"], r["was_edited"]) for r in rows]
    spark.createDataFrame(opn, "post_id string, created_at timestamp, year int, split string, op_delta boolean, "
                               "op_delta_deltabot boolean, op_delta_flair boolean, n_comments long, title_only boolean, "
                               "was_edited boolean").write.mode("overwrite").parquet(os.path.join(data_dir, "parquet", "openness", "posts"))
    os.makedirs(config_dir, exist_ok=True)
    with open(os.path.join(config_dir, "u1_post_topic.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["post_id", "split", "cluster", "broad_topic"])
        for r in rows:
            w.writerow([r["post_id"], "test" if r["year"] == 2017 else "train", TOPICS.index(r["topic"]), r["topic"]])