import os

import pytest
from pyspark.sql import functions as F

from cmv.flags import announcement_candidates, op_award_threads, post_flags, read_exclusions, repeat_award_threads
from cmv.labels import delta_labels, post_labels, rule2_labels
from helpers import values

EXCLUSIONS = os.path.join(os.path.dirname(__file__), "fixtures", "exclusions.csv")


@pytest.fixture(scope="module")
def flagged(spark, marked):
    posts, comments = marked
    comments = rule2_labels(delta_labels(comments))
    return post_flags(post_labels(posts, comments), comments, read_exclusions(spark, EXCLUSIONS)).cache()


def test_removed(flagged):
    removed_by = values(flagged, "post_id", "removed_by")
    assert removed_by["t3_rmflair"] == "flair" and removed_by["t3_rmauto"] == "automod"
    assert removed_by["t3_conf"] is None
    assert sum(values(flagged, "post_id", "removed").values()) == 2


def test_exclusions(flagged):
    assert values(flagged, "post_id", "announcement")["t3_mod"]
    assert not values(flagged, "post_id", "announcement")["t3_conf"]
    joke = values(flagged, "post_id", "joke_deltas")
    assert joke["t3_nest"] and not joke["t3_conf"]


def test_text_flags(flagged):
    assert values(flagged, "post_id", "post_text")["t3_edit"] == 'Taxes are fine\nTaxes are "fair" and good.'
    assert values(flagged, "post_id", "title_only")["t3_flair"]
    assert not values(flagged, "post_id", "title_only")["t3_conf"]
    no_text = values(flagged, "post_id", "no_usable_text")
    assert no_text["t3_empty"] and sum(no_text.values()) == 1


def test_duplicates(flagged):
    duplicate_of = values(flagged, "post_id", "duplicate_of")
    assert duplicate_of["t3_dupb"] == "t3_dupa" and duplicate_of["t3_dupa"] is None
    assert sum(v is not None for v in duplicate_of.values()) == 1


def test_edited_and_split(flagged):
    edited = values(flagged, "post_id", "was_edited")
    assert edited["t3_edit"] and not edited["t3_conf"]
    split = values(flagged, "post_id", "split")
    assert split["t3_edit"] == "test" and split["t3_nye"] == "train" and split["t3_conf"] == "train"


def test_review_lists(flat_posts, marked):
    assert values(announcement_candidates(flat_posts), "post_id", "signs") == {"t3_mod": "moderator,stickied,title"}
    repeats = repeat_award_threads(delta_labels(marked[1]))
    assert values(repeats, "post_id", "n_awards") == {"t3_nest": 2}


# (post_id, comment_id, parent_id, is_award, award_by_op, is_op)
THREADS = [
    ("t3_a", "t1_r1", "t3_a", False, None, False),
    ("t3_a", "t1_r2", "t3_a", False, None, False),
    ("t3_a", "t1_r3", "t3_a", False, None, False),
    ("t3_a", "t1_a1", "t1_r1", True, True, True),
    ("t3_a", "t1_a2", "t1_r1", True, True, True),
    ("t3_a", "t1_a3", "t1_r2", True, True, True),
    ("t3_b", "t1_s1", "t3_b", False, None, False),
    ("t3_b", "t1_s2", "t3_b", False, None, False),
    ("t3_b", "t1_s3", "t3_b", False, None, False),
    ("t3_b", "t1_s4", "t3_b", False, None, False),
    ("t3_b", "t1_b1", "t1_s1", True, False, False),
    ("t3_b", "t1_b2", "t1_s1", True, False, False),
    ("t3_b", "t1_b3", "t1_s2", True, True, True),
    ("t3_c", "t1_u1", "t3_c", False, None, False),
    ("t3_c", "t1_u2", "t3_c", False, None, False),
    ("t3_c", "t1_u3", "t3_c", False, None, False),
    ("t3_c", "t1_u4", "t3_c", False, None, False),
    ("t3_c", "t1_u5", "t3_c", False, None, False),
    ("t3_c", "t1_c1", "t1_u1", True, True, True),
    ("t3_c", "t1_c2", "t1_u2", True, True, True),
]


def test_op_award_lists(spark):
    schema = "post_id string, comment_id string, parent_id string, is_award boolean, award_by_op boolean, is_op boolean"
    comments = spark.createDataFrame(THREADS, schema).withColumn("is_bot", F.lit(False)).withColumn("is_mod", F.lit(False))
    assert values(repeat_award_threads(comments), "post_id", "n_awards") == {"t3_a": 2}
    assert values(op_award_threads(comments), "post_id", "share") == {"t3_a": 2 / 3}
    assert values(op_award_threads(comments, min_receivers=2), "post_id", "receivers") == {"t3_a": 2, "t3_c": 2}
