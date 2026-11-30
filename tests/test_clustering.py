import numpy as np
import pytest
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F

from cmv.clustering import (SEEDS, assign, centres, fit, load_model, pick, random_partition, rank, save_model,
                            silhouette, stability, tfidf_kmeans)
from helpers import values


@pytest.fixture(scope="module")
def synthetic(spark):
    rng = np.random.default_rng(0)
    rows = []
    for group in range(3):
        for i in range(30):
            v = np.eye(8)[group] + rng.normal(0, 0.05, 8)
            rows.append((f"t3_{group}_{i}", "train", Vectors.dense(v / np.linalg.norm(v))))
    return spark.createDataFrame(rows, ["post_id", "split", "features"]).cache()


@pytest.mark.parametrize("algorithm", ["kmeans", "bisecting"])
def test_fit_finds_three_groups(spark, synthetic, algorithm, tmp_path):
    model = fit(synthetic, algorithm, 3, 1)
    assert silhouette(model.transform(synthetic)) > 0.7
    paths = []
    for seed in SEEDS:
        path = str(tmp_path / f"{algorithm}_{seed}")
        labels = fit(synthetic, algorithm, 3, seed).transform(synthetic)
        labels.select("post_id", F.col("prediction").alias("cluster")).write.parquet(path)
        paths.append(path)
    assert stability(spark, paths) == pytest.approx(1.0)


@pytest.mark.parametrize("algorithm", ["kmeans", "bisecting"])
def test_saved_model_gives_same_labels(synthetic, algorithm, tmp_path):
    model = fit(synthetic, algorithm, 3, 1)
    save_model(model, str(tmp_path / "m"))
    before = values(model.transform(synthetic), "post_id", "prediction")
    after = values(load_model(str(tmp_path / "m")).transform(synthetic), "post_id", "prediction")
    assert before == after


def test_assign_labels_every_post(synthetic, tmp_path):
    posts = synthetic.withColumn("split", F.when(F.col("post_id").startswith("t3_2_"), "test").otherwise("train"))
    save_model(fit(synthetic, "kmeans", 3, 1), str(tmp_path / "m"))
    out = assign(posts, load_model(str(tmp_path / "m")))
    assert out.columns == ["post_id", "split", "cluster"] and out.count() == 90
    assert {r.cluster for r in out.collect()} == {0, 1, 2}
    assert out.where(F.col("split") == "test").count() == 30


def test_centres_unit_length(synthetic, tmp_path):
    save_model(fit(synthetic, "bisecting", 3, 1), str(tmp_path / "m"))
    c = centres(load_model(str(tmp_path / "m")))
    assert c.shape == (3, 8) and np.allclose(np.linalg.norm(c, axis=1), 1.0)


def test_random_partition_sizes_and_seed(spark):
    df = spark.createDataFrame([(str(i),) for i in range(5)], ["post_id"])
    a = random_partition(df, {0: 3, 1: 2}, seed=7)
    assert sorted(r.cluster for r in a.collect()) == [0, 0, 0, 1, 1]
    assert values(a, "post_id", "cluster") == values(random_partition(df, {0: 3, 1: 2}, seed=7), "post_id", "cluster")


def test_tfidf_kmeans_separates_groups_and_drops_empty(spark):
    rows = [(f"c{i}", "cats kittens purring whiskers") for i in range(5)] + \
           [(f"m{i}", "markets stocks bonds inflation") for i in range(5)] + [("e0", "it is the"), ("r0", "zebra giraffe")]
    out = values(tfidf_kmeans(spark.createDataFrame(rows, ["post_id", "post_text"]), 2, 1, min_df=2), "post_id", "cluster")
    assert "e0" not in out and "r0" not in out and len(out) == 10
    assert len({out[f"c{i}"] for i in range(5)}) == 1 and out["c0"] != out["m0"]


def run(mean, low, high, stability):
    return {"mean": mean, "min": low, "max": high, "stability": stability}


def test_pick_clear_winner():
    summary = {("kmeans", 25): run(0.10, 0.0995, 0.1005, 0.5), ("kmeans", 30): run(0.08, 0.0795, 0.0805, 0.9)}
    assert pick(list(summary), summary) == ("kmeans", 25)


def test_pick_tie_goes_to_stability():
    summary = {("kmeans", 25): run(0.0810, 0.0800, 0.0820, 0.6), ("kmeans", 30): run(0.0805, 0.0800, 0.0810, 0.7)}
    assert pick(list(summary), summary) == ("kmeans", 30)


def test_pick_tie_same_stability_goes_to_smaller_k():
    summary = {("kmeans", 35): run(0.08, 0.079, 0.081, 0.6), ("kmeans", 30): run(0.08, 0.079, 0.081, 0.6)}
    assert pick(list(summary), summary) == ("kmeans", 30)


def test_pick_full_tie_goes_to_kmeans():
    summary = {("bisecting", 30): run(0.08, 0.08, 0.08, 0.6), ("kmeans", 30): run(0.08, 0.08, 0.08, 0.6)}
    assert pick(list(summary), summary) == ("kmeans", 30)


def test_rank_orders_by_repeated_pick():
    summary = {("kmeans", 25): run(0.06, 0.059, 0.061, 0.5), ("kmeans", 30): run(0.10, 0.099, 0.101, 0.5),
               ("kmeans", 35): run(0.08, 0.079, 0.081, 0.5)}
    assert rank(list(summary), summary) == [("kmeans", 30), ("kmeans", 35), ("kmeans", 25)]

