import os
import sys

import numpy as np
import pytest
from pyspark import SparkContext
from pyspark.sql import SparkSession

from cmv.config import spark_conf
from cmv.embed import embed_posts

pytestmark = pytest.mark.sparknlp


@pytest.fixture(scope="module")
def nlp_spark():
    if SparkContext._active_spark_context is not None:
        pytest.fail("a plain Spark session is already running; run these tests alone with -m sparknlp")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    conf = spark_conf({"CMV_SPARK_MASTER": "local[2]", "CMV_DRIVER_MEMORY": "4g", "CMV_SHUFFLE_PARTITIONS": "2"},
                      sparknlp=True)
    builder = SparkSession.builder.appName("cmv-tests-sparknlp")
    for key, value in conf.items():
        builder = builder.config(key, value)
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def test_one_unit_vector_per_post(nlp_spark):
    posts = nlp_spark.createDataFrame(
        [("t3_a", "train", "Dogs are loyal pets"), ("t3_b", "train", "Puppies make faithful companions"),
         ("t3_c", "test", "The stock market fell today")], ["post_id", "split", "post_text"])
    out = embed_posts(posts)
    assert out.columns == ["post_id", "split", "features"]
    rows = {r.post_id: r for r in out.collect()}
    assert set(rows) == {"t3_a", "t3_b", "t3_c"} and rows["t3_c"].split == "test"
    v = {k: r.features.toArray() for k, r in rows.items()}
    assert all(len(x) == 384 and abs(np.linalg.norm(x) - 1) < 1e-4 for x in v.values())
    assert v["t3_a"] @ v["t3_b"] > v["t3_a"] @ v["t3_c"]


def test_long_post_is_cut_not_dropped(nlp_spark):
    posts = nlp_spark.createDataFrame([("t3_long", "train", "word " * 2000)], ["post_id", "split", "post_text"])
    assert len(embed_posts(posts).first().features) == 384
