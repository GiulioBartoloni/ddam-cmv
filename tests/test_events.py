from datetime import date

import pytest

from cmv.events import estimates, group_stats, pooled, read_events, tag_posts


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
    assert (e["known_wave"], e["comments_wave"]) == (10, 100)


def test_estimates_empty_group_gives_none():
    stats = {(1, "A", True, "wave"): group(3, 0, 0, 10, 1), (1, "A", True, "calm"): group(20, 20, 5, 100, 2),
             (1, "A", False, "wave"): group(100, 100, 30, 100, 3), (1, "A", False, "calm"): group(400, 100, 30, 100, 3)}
    [e] = estimates(stats)
    assert e["openness"] is None and e["hostility"] == pytest.approx(8)


def test_pooled_weights_and_skips_none():
    per_event = [
        {"cluster": 1, "event": "A", "attention": 2.0, "openness": -0.1, "hostility": None, "known_wave": 1, "comments_wave": 9},
        {"cluster": 1, "event": "B", "attention": 4.0, "openness": 0.1, "hostility": 2.0, "known_wave": 3, "comments_wave": 5},
    ]
    [p] = pooled(per_event)
    assert p["openness"] == pytest.approx((-0.1 * 1 + 0.1 * 3) / 4)
    assert p["hostility"] == pytest.approx(2.0)
    assert p["attention"] == pytest.approx(3.0)
