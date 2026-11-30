import numpy as np
import pytest
from pyspark.ml.linalg import Vectors

from cmv.describe import apply_grouping, ctfidf, nearest_posts, read_topics, shape_profiles, top_words, word_counts
from helpers import values


def test_ctfidf_hand_computed():
    w = ctfidf(np.array([[2, 0, 2], [0, 4, 0]]))
    assert w[0, 0] == pytest.approx(0.5 * np.log(1 + 4 / 2))
    assert w[1, 1] == pytest.approx(1.0 * np.log(1 + 4 / 4))


def test_top_words():
    assert top_words(np.array([[0.1, 0.9, 0.5]]), ["a", "b", "c"], n=2) == [["b", "c"]]


def test_word_counts(spark):
    texts = spark.createDataFrame([("a", "apple apple the banana"), ("b", "cherry it")], ["post_id", "post_text"])
    labels = spark.createDataFrame([("a", 0), ("b", 1)], ["post_id", "cluster"])
    counts, vocab = word_counts(texts, labels, min_df=1)
    assert sorted(vocab) == ["apple", "banana", "cherry"]
    assert counts[0, vocab.index("apple")] == 2 and counts[1, vocab.index("cherry")] == 1


def test_nearest_posts(spark):
    emb = spark.createDataFrame([(p, Vectors.dense(v)) for p, v in
                                 [("a", [1.0, 0.0]), ("b", [0.8, 0.6]), ("c", [0.0, 1.0])]], ["post_id", "features"])
    labels = spark.createDataFrame([("a", 0), ("b", 0), ("c", 1)], ["post_id", "cluster"])
    assert nearest_posts(emb, labels, np.array([[1.0, 0.0], [0.0, 1.0]]), n=2) == {0: ["a", "b"], 1: ["c"]}


def test_shape_profiles_flags_use_training_posts(spark):
    rows = [(f"a{i}", "train", 0, 2015, i < 3) for i in range(4)] + \
           [(f"b{i}", "train", 1, 2013 + i % 2, False) for i in range(6)] + \
           [("b6", "test", 1, 2017, True)]
    df = spark.createDataFrame(rows, ["post_id", "split", "cluster", "year", "title_only"])
    got = {p["cluster"]: p for p in shape_profiles(df.select("post_id", "split", "cluster"),
                                                   df.select("post_id", "year", "title_only"))}
    assert got[0]["n_train"] == 4 and got[0]["title_only_share"] == pytest.approx(0.75)
    assert got[0]["flag_title_only"] and got[0]["flag_year"]
    assert got[1]["n_test"] == 1 and got[1]["title_only_share"] == 0
    assert not got[1]["flag_title_only"] and not got[1]["flag_year"]


@pytest.fixture
def post_cluster(spark):
    return spark.createDataFrame([("a", "train", 0), ("b", "train", 1), ("c", "test", 1)], ["post_id", "split", "cluster"])


def topic(cluster, broad):
    return {"cluster": cluster, "name": f"n{cluster}", "broad_topic": broad, "reason": "r"}


@pytest.mark.parametrize("topics", [
    [topic(0, "X")],
    [topic(0, "X"), topic(1, "Y"), topic(2, "Z")],
    [topic(0, "X"), topic(0, "X"), topic(1, "Y")],
    [topic(0, "X"), topic(1, "")],
])
def test_apply_grouping_rejects_bad_mapping(post_cluster, topics):
    with pytest.raises(ValueError):
        apply_grouping(post_cluster, topics)


def test_apply_grouping(post_cluster):
    out = apply_grouping(post_cluster, [topic(0, "X"), topic(1, "Y")])
    assert out.columns == ["post_id", "split", "cluster", "broad_topic"]
    assert values(out, "post_id", "broad_topic") == {"a": "X", "b": "Y", "c": "Y"}


def test_read_topics(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("cluster,name,broad_topic,reason\n0,Guns,Law and crime,gun words\n")
    assert read_topics(str(path)) == [{"cluster": 0, "name": "Guns", "broad_topic": "Law and crime", "reason": "gun words"}]
