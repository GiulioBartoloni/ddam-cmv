import json

from cmv.flatten import count_unparsed, walk_comments
from helpers import seconds, values


def test_posts_parsed(lines, flat_posts):
    assert flat_posts.count() == 16
    assert count_unparsed(lines) == 1


def test_post_fields(flat_posts):
    assert seconds(flat_posts, "post_id", "created_at")["t3_edit"] == 1488326400
    assert values(flat_posts, "post_id", "edited")["t3_edit"] == "1488400000"
    assert values(flat_posts, "post_id", "edited")["t3_conf"] == "false"
    assert values(flat_posts, "post_id", "stickied")["t3_flair"] is None
    assert values(flat_posts, "post_id", "selftext")["t3_flair"] is None


def test_utc_year_on_new_years_eve(flat_posts, flat_comments):
    assert values(flat_posts, "post_id", "year")["t3_nye"] == 2016
    assert values(flat_comments, "comment_id", "year")["t1_n1"] == 2016


def test_comments_flattened(flat_comments):
    assert flat_comments.count() == 45
    assert values(flat_comments, "comment_id", "parent_id")["t1_d3"] == "t1_d2"
    assert values(flat_comments, "comment_id", "depth")["t1_d3"] == 2
    assert values(flat_comments, "comment_id", "depth")["t1_d1"] == 0
    assert values(flat_comments, "comment_id", "post_id")["t1_d1"] == "t3_nest"
    assert values(flat_comments, "comment_id", "body")["t1_c2"].startswith("∆")
    assert values(flat_comments, "comment_id", "body")["t1_m1"] is None
    assert seconds(flat_comments, "comment_id", "created_at")["t1_c2"] == 1433116920


def test_bad_line_gives_no_comments():
    assert walk_comments("{not json") == []


def test_deep_tree():
    node = {"id": "z0", "author": "a", "parent_id": "t3_deep", "created_utc": "1433116800", "body": "x", "children": []}
    top = node
    for i in range(1, 2000):
        child = dict(node, id=f"z{i}", parent_id=f"t1_z{i - 1}", children=[])
        node["children"] = [child]
        node = child
    line = json.dumps({"id": "t3_deep", "created_utc": "1433116800", "comments": [top]})
    rows = walk_comments(line)
    assert len(rows) == 2000
    assert max(row[3] for row in rows) == 1999
