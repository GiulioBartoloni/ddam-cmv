from pyspark.sql import functions as F

from cmv.datasets import hostility, openness, rule2_events, u1
from helpers import values

OPEN = {"t3_conf", "t3_old", "t3_flair", "t3_ftf", "t3_rule2", "t3_dupa", "t3_edit", "t3_nye"}
WIDE = OPEN | {"t3_nest", "t3_delop", "t3_unans"}


def ids(df):
    return {row.post_id for row in df.select("post_id").collect()}


def test_membership(clean):
    posts = clean[0]
    assert ids(openness(posts)) == OPEN
    assert ids(hostility(posts)) == WIDE
    assert ids(u1(posts)) == WIDE


def test_columns(clean):
    posts, comments = clean
    assert u1(posts).columns == [
        "post_id", "created_at", "year", "split", "title_only", "election_flair", "post_text",
    ]
    assert openness(posts).columns == [
        "post_id", "created_at", "year", "split", "op_delta", "op_delta_deltabot", "op_delta_flair",
        "n_comments", "title_only", "was_edited",
    ]
    assert hostility(posts).columns == ["post_id", "created_at", "year", "split", "n_comments", "n_rule2", "op_deleted"]
    events = rule2_events(comments, hostility(posts))
    assert events.columns == ["note_id", "post_id", "removed_comment_id", "note_at", "removed_created_at", "removed_author"]
    rows = [tuple(row) for row in events.select("post_id", "removed_comment_id", "removed_author").collect()]
    assert rows == [("t3_rule2", "t1_q1", None)]


def test_no_leaky_columns(clean):
    posts, comments = clean
    leaky = {"score", "link_flair_text", "num_comments", "edited", "author_flair_text", "author"}
    for df in (u1(posts), openness(posts), hostility(posts), rule2_events(comments, hostility(posts))):
        assert not leaky & set(df.columns)


def test_election_flair(clean):
    posts = clean[0].withColumn(
        "link_flair_text",
        F.when(F.col("post_id") == "t3_conf", "[Election]")
        .when(F.col("post_id") == "t3_nest", "[OP ∆/Election]")
        .otherwise(F.col("link_flair_text")),
    )
    got = values(u1(posts), "post_id", "election_flair")
    assert got["t3_conf"] is True and got["t3_nest"] is True
    assert got["t3_flair"] is False and got["t3_old"] is False
