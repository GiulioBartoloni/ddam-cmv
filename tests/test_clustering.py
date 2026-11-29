import numpy as np
import pytest
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F

from cmv.clustering import SEEDS, assign, centres, fit, load_model, save_model, silhouette, stability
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
