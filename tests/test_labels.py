
from cmv.authors import null_deleted_authors
from cmv.labels import delta_labels, post_labels, rule2_labels
from helpers import seconds, values


def test_marks(marked):
    comments = marked[1]
    is_bot = values(comments, "comment_id", "is_bot")
    is_op = values(comments, "comment_id", "is_op")
    assert is_bot["t1_c3"] and is_bot["t1_q4"] and not is_bot["t1_c1"]
    assert is_op["t1_c2"] and not is_op["t1_c1"]
    assert values(comments, "comment_id", "is_mod")["t1_q2"]
    assert values(comments, "comment_id", "author_deleted")["t1_h2"]
    assert values(marked[0], "post_id", "op_deleted")["t3_delop"]


def test_deleted_authors_become_null(marked):
    authors = values(null_deleted_authors(marked[1]), "comment_id", "author")
    assert authors["t1_c1"] == "bob"
    assert authors["t1_h2"] is None


def test_confirmations(marked):
    labelled = delta_labels(marked[1])
    confirmations = {k for k, v in values(labelled, "comment_id", "is_confirmation").items() if v}
    assert confirmations == {"t1_c3", "t1_c4", "t1_d5", "t1_d7", "t1_d9", "t1_h3", "t1_j3", "t1_j6", "t1_j9", "t1_o2"}


def test_awards_and_receivers(marked):
    labelled = delta_labels(marked[1])
    by_op = values(labelled, "comment_id", "award_by_op")
    got = values(labelled, "comment_id", "received_delta")
    got_op = values(labelled, "comment_id", "received_op_delta")
    assert by_op["t1_c2"] is True and by_op["t1_d8"] is False
    assert by_op["t1_h2"] is None and by_op["t1_c1"] is None
    assert got_op["t1_c1"] and got_op["t1_d3"] and got_op["t1_j1"] and got_op["t1_j4"]
    assert got["t1_d1"] and got_op["t1_d1"] is False
    assert got["t1_h1"] and got_op["t1_h1"] is None
    assert not got["t1_c5"] and not got["t1_o1"]
    first = seconds(labelled, "comment_id", "first_op_award_at")
    assert first["t1_c1"] == 1433116920 and first["t1_d3"] == 1433203440


def test_award_counted_once(marked):
    labelled = delta_labels(marked[1])
    awards = {k for k, v in values(labelled, "comment_id", "is_award").items() if v}
    assert awards == {"t1_c2", "t1_d4", "t1_d6", "t1_d8", "t1_h2", "t1_j2", "t1_j5", "t1_j8"}


def test_rule2(marked):
    labelled = rule2_labels(marked[1])
    assert values(labelled, "comment_id", "is_rule2_note")["t1_q2"]
    assert not values(labelled, "comment_id", "is_rule2_note")["t1_x3"]
    removed = values(labelled, "comment_id", "rule2_removed")
    assert removed["t1_q1"] and not removed["t1_q3"]
    assert seconds(labelled, "comment_id", "rule2_note_at")["t1_q1"] == 1433462520


def test_post_labels(marked):
    posts, comments = marked
    posts = post_labels(posts, rule2_labels(delta_labels(comments)))
    awards = values(posts, "post_id", "n_op_awards")
    assert {k: awards[k] for k in ("t3_conf", "t3_nest", "t3_old", "t3_ftf", "t3_delop")} == {
        "t3_conf": 1, "t3_nest": 1, "t3_old": 2, "t3_ftf": 0, "t3_delop": None}
    op = values(posts, "post_id", "op_delta")
    assert op["t3_conf"] and op["t3_flair"] and op["t3_ftf"]
    assert op["t3_delop"] is None and op["t3_dupa"] is False
    assert values(posts, "post_id", "op_delta_deltabot")["t3_flair"] is False
    assert values(posts, "post_id", "n_rule2")["t3_rule2"] == 1
    n = values(posts, "post_id", "n_comments")
    assert (n["t3_conf"], n["t3_nest"], n["t3_rule2"], n["t3_unans"], n["t3_rmauto"], n["t3_mod"]) == (4, 6, 2, 1, 0, 0)
    answered = values(posts, "post_id", "answered")
    assert answered["t3_conf"] and answered["t3_delop"]
    assert not answered["t3_unans"] and not answered["t3_mod"]
