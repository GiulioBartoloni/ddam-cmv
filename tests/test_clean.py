from cmv.clean import COMMENT_COLUMNS, POST_COLUMNS
from helpers import values


def test_columns(clean):
    posts, comments = clean
    assert posts.columns == POST_COLUMNS
    assert comments.columns == COMMENT_COLUMNS
    assert (posts.count(), comments.count()) == (16, 45)


def test_authors_kept_deleted_null(clean):
    posts, comments = clean
    comment_authors = set(values(comments, "comment_id", "author").values())
    post_authors = set(values(posts, "post_id", "author").values())
    assert {"bob", "dan", "DeltaBot"} <= comment_authors and "[deleted]" not in comment_authors
    assert "dan" in post_authors and "[deleted]" not in post_authors and None in post_authors


def test_body_state(clean):
    comments = clean[1]
    state = values(comments, "comment_id", "body_state")
    body = values(comments, "comment_id", "body")
    assert (state["t1_h2"], body["t1_h2"]) == ("deleted", None)
    assert state["t1_m1"] == "empty" and state["t1_c1"] == "text"
    assert body["t1_c1"] == "Argument"
