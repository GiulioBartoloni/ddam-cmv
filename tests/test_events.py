from datetime import date

import pytest

from cmv.events import bootstrap, estimates, group_stats, pooled, read_events, tag_posts


def test_read_events(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("cluster,event,date,source\n1,A,2016-06-01,x\n1,B,2016-08-01,y\n")
    events = read_events(str(path))
    assert events[0]["cluster"] == 1 and events[0]["date"] == date(2016, 6, 1) and events[1]["event"] == "B"


def test_read_events_rejects_overlapping_waves(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("cluster,event,date,source\n1,A,2016-06-01,x\n1,B,2016-06-10,y\n")
    with pytest.raises(ValueError):
        read_events(str(path))


def test_tag_posts(spark):
    # Topic cluster 1 has events A and B (61 days apart), topic cluster 2 has C; cluster 9 is a control cluster.
    events = [{"cluster": 1, "event": "A", "date": date(2016, 6, 1)},
              {"cluster": 1, "event": "B", "date": date(2016, 8, 1)},
              {"cluster": 2, "event": "C", "date": date(2016, 6, 1)}]
    posts = spark.createDataFrame([
        ("wave_day0", date(2016, 6, 1), 1),
        ("wave_day13", date(2016, 6, 14), 1),
        ("day14", date(2016, 6, 15), 1),        # after A's wave, inside A's margin: neither
        ("calm", date(2016, 3, 1), 1),          # calm for A and for B
        ("far", date(2015, 6, 1), 1),           # more than 182 days from both
        ("margin_b", date(2016, 7, 10), 1),     # inside B's margin, so not calm for A
        ("control_calm", date(2016, 3, 1), 9),
        ("control_wave", date(2016, 6, 5), 9),  # in A's and C's wave, inside A's margin for B
        ("other_topic", date(2016, 3, 1), 2),   # dropped for A and B, calm topic post for C
        ("before2", date(2016, 5, 30), 1),      # 2 days before A: not wave, inside the margin
        ("before5", date(2016, 5, 27), 1),
        ("day28", date(2016, 6, 29), 1),        # exactly 28 days after A: still inside the margin
        ("day29", date(2016, 6, 30), 1),        # 29 days after A: calm for A and B
        ("day182", date(2016, 11, 30), 1),      # last day of A's window: calm for A and B
        ("day183", date(2016, 12, 1), 1),       # outside A's window, calm for B only
    ], "post_id string, day date, cluster int")
    got = {tuple(r) for r in tag_posts(posts, events).collect()}
    assert got == {
        ("wave_day0", "A", 1, "wave", True),
        ("wave_day13", "A", 1, "wave", True),
        ("calm", "A", 1, "calm", True),
        ("calm", "B", 1, "calm", True),
        ("control_calm", "A", 1, "calm", False),
        ("control_calm", "B", 1, "calm", False),
        ("control_calm", "C", 2, "calm", False),
        ("control_wave", "A", 1, "wave", False),
        ("control_wave", "C", 2, "wave", False),
        ("other_topic", "C", 2, "calm", True),
        ("day29", "A", 1, "calm", True), ("day29", "B", 1, "calm", True),
        ("day182", "A", 1, "calm", True), ("day182", "B", 1, "calm", True),
        ("day183", "B", 1, "calm", True),
    }


def test_group_stats(spark):
    tagged = spark.createDataFrame([
        (1, "A", True, "wave", True, 10, 1), (1, "A", True, "wave", None, 5, 0), (1, "A", False, "calm", False, 0, 0),
    ], "cluster int, event string, in_topic boolean, period string, op_delta boolean, n_comments long, n_rule2 long")
    got = group_stats(tagged)
    assert got[1, "A", True, "wave"] == {"posts": 2, "known": 1, "deltas": 1, "comments": 15, "removals": 1}
    assert got[1, "A", False, "calm"]["deltas"] == 0


def group(posts, known, deltas, comments, removals):
    return {"posts": posts, "known": known, "deltas": deltas, "comments": comments, "removals": removals}


def test_estimates_hand_computed():
    stats = {(1, "A", True, "wave"): group(10, 10, 2, 100, 6), (1, "A", True, "calm"): group(20, 20, 5, 100, 2),
             (1, "A", False, "wave"): group(100, 100, 30, 100, 3), (1, "A", False, "calm"): group(400, 100, 20, 100, 1)}
    [e] = estimates(stats)
    assert e["attention"] == pytest.approx((10 / 100) / (20 / 400))         # topic share of posts doubles
    assert e["openness"] == pytest.approx((0.2 - 0.25) - (0.3 - 0.2))       # -0.15
    assert e["hostility"] == pytest.approx((6 - 2) - (3 - 1))               # +2 removals per 100 comments
    assert e["engagement"] == pytest.approx((10 - 5) - (1 - 0.25))          # comments per post
    assert (e["openness_calm"], e["hostility_calm"], e["engagement_calm"]) == pytest.approx((0.25, 2, 5))
    assert (e["known_wave"], e["comments_wave"], e["posts_wave"]) == (10, 100, 10)


def test_estimates_empty_group_gives_none():
    stats = {(1, "A", True, "wave"): group(3, 0, 0, 10, 1), (1, "A", True, "calm"): group(20, 20, 5, 100, 2),
             (1, "A", False, "wave"): group(100, 100, 30, 100, 3), (1, "A", False, "calm"): group(400, 100, 30, 100, 3)}
    [e] = estimates(stats)
    assert e["openness"] is None and e["hostility"] == pytest.approx(8)


def event(cluster, attention, openness, known, base):
    return {"cluster": cluster, "event": "x", "attention": attention, "openness": openness, "openness_calm": base,
            "hostility": None, "hostility_calm": None, "engagement": 1.0, "engagement_calm": 2.0,
            "known_wave": known, "comments_wave": 5, "posts_wave": 2 * known}


def test_pooled_weights_skips_none_and_adds_overall():
    rows = {p["cluster"]: p for p in pooled([event(1, 2.0, -0.1, 1, 0.2), event(1, 4.0, None, 2, 0.3), event(2, 6.0, 0.1, 3, 0.4)])}
    assert rows[1]["openness"] == pytest.approx(-0.1) and rows[1]["attention"] == pytest.approx(3.0)
    assert rows[1]["hostility"] is None
    assert rows["all"]["events"] == 3
    assert rows["all"]["openness"] == pytest.approx((-0.1 * 1 + 0.1 * 3) / 4)
    assert rows["all"]["openness_calm"] == pytest.approx((0.2 * 1 + 0.3 * 2 + 0.4 * 3) / 6)


def boot_rows(varied: bool) -> list[tuple]:
    # One event, four groups of 20 posts: (post_id, cluster, event, in_topic, period, op_delta, n_comments, n_rule2).
    rows = []
    for in_topic in (True, False):
        for period in ("wave", "calm"):
            for i in range(20):
                delta, comments, removals = (i % 3 == 0, 5 + i, i % 4) if varied else (True, 10, 1)
                rows.append((f"{in_topic}{period}{i}", 1, "A", in_topic, period, None if varied and i == 7 else delta, comments, removals))
    return rows


def test_bootstrap_same_seed_same_intervals():
    assert bootstrap(boot_rows(True), n=100, seed=1) == bootstrap(boot_rows(True), n=100, seed=1)


def test_bootstrap_identical_posts_give_zero_width():
    # Every post has a delta, 10 comments and 1 removal: the rates can't move, only the group sizes can.
    per_event, per_topic = bootstrap(boot_rows(False), n=50, seed=1)
    assert per_event[1, "A", "openness"] == pytest.approx((0, 0)) and per_topic[1, "hostility"] == pytest.approx((0, 0))
    assert per_topic["all", "engagement"] == pytest.approx((0, 0))
    lo, hi = per_event[1, "A", "attention"]
    assert lo < 1 < hi


def test_bootstrap_interval_contains_point_and_has_width():
    rows = boot_rows(True)
    stats = {}
    for _, cluster, event, in_topic, period, delta, comments, removals in rows:
        g = stats.setdefault((cluster, event, in_topic, period), dict.fromkeys(["posts", "known", "deltas", "comments", "removals"], 0))
        g["posts"] += 1; g["known"] += delta is not None; g["deltas"] += bool(delta); g["comments"] += comments; g["removals"] += removals
    point = estimates(stats)[0]
    per_event, _ = bootstrap(rows, n=300, seed=1)
    for m in ("attention", "openness", "hostility", "engagement"):
        lo, hi = per_event[1, "A", m]
        assert lo < hi and lo <= point[m] <= hi


def test_bootstrap_shared_posts_move_together():
    # Events A and B use the very same posts, so their estimates must move together in every resample:
    # the topic interval can't be narrower than each event's own.
    rows = boot_rows(True)
    per_event, per_topic = bootstrap(rows + [(p, c, "B", *rest) for p, c, _, *rest in rows], n=200, seed=1)
    assert per_topic[1, "openness"] == pytest.approx(per_event[1, "A", "openness"])
