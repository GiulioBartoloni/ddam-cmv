from datetime import date

import pytest

from cmv.events import read_events, tag_posts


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
