import csv

from cmv.quality import write_rows


def test_write_rows(tmp_path):
    path = tmp_path / "out" / "rows.csv"
    write_rows(str(path), ["a", "b"], [("x", 1), ("y", None)])
    with open(path, newline="") as f:
        assert list(csv.reader(f)) == [["a", "b"], ["x", "1"], ["y", ""]]


REQUIRED = {
    "unparsed lines", "duplicate post_id", "duplicate comment_id", "post body [deleted]", "post body [removed]",
    "removed by flair", "removed by AutoModerator notice", "announcement", "duplicate text", "no usable text",
    "OP deleted", "not answered", "joke deltas", "comment body [deleted]", "comment body [removed]",
    "bot comments", "moderator comments", "comment before its post", "comment before its parent",
    "num_comments differs from comments collected", "kept in u1/posts", "kept in openness/posts",
    "kept in hostility/posts",
}


def test_checks(flat_posts, flat_comments, clean):
    from cmv.datasets import hostility, openness, u1
    from cmv.quality import checks

    posts, comments = clean
    datasets = {"u1/posts": u1(posts), "openness/posts": openness(posts), "hostility/posts": hostility(posts)}
    rows = checks(flat_posts, flat_comments, posts, comments, datasets, unparsed=1)
    got = {row[1]: row for row in rows}
    assert REQUIRED <= got.keys()
    assert got["unparsed lines"][3] == 1
    assert got["comment before its post"][3] == 0
    assert got["removed by flair"][2:] == (16, 1, 6.25)
    assert got["kept in openness/posts"][3] == 8
    assert any(row[1].startswith("null ") for row in rows)
    assert "removed by flair, 2015" in got


def test_distributions(clean):
    from cmv.quality import distributions

    rows = {row[0]: row for row in distributions(clean[0])}
    assert set(rows) == {"post words", "real comments per post"}
    assert rows["real comments per post"][4] == 6
