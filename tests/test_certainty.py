import os

import pytest

import synthetic
from cmv.certainty import (adjusted_model, gap, group_rates, lexicon_pattern, load_lists, positive_median, read_hyland,
                           term_table, with_levels, with_scores, wilson)
from helpers import values

HYLAND = os.path.join(os.path.dirname(__file__), "..", "config", "hyland_lexicon.csv")
# Small lists with the same keys as the real ones (the two Hyland lists), so most tests don't depend on the file
LISTS = {"hyland_hedges": ["maybe", "kind of", "about", "may", "rather", "doubt", "certain extent"],
         "hyland_boosters": ["never", "certain", "no doubt", "always"]}


def scored(spark, texts: dict, lists=LISTS):
    return with_scores(spark.createDataFrame(list(texts.items()), ["post_id", "post_text"]), lists)


def test_read_hyland_file():
    hedges, boosters, left_out = read_hyland(HYLAND)
    assert (len(hedges), len(boosters), left_out) == (101, 63, ["must (possibility)"])
    assert "rather" in hedges and "rather x" not in hedges and "often" in hedges
    assert not set(hedges) & set(boosters)
    assert load_lists(HYLAND) == {"hyland_hedges": hedges, "hyland_boosters": boosters}


def test_pattern_keeps_whole_words_only():
    assert lexicon_pattern(["maybe", "kind of"]) == r"\b(kind\s+of|maybe)\b"


def test_counts_hand_computed(spark):
    out = scored(spark, {
        "a": "Maybe it is KIND\n  of true. Never never",   # hedges: maybe and "kind of"; certainty words: never twice
        "b": "Maybelline is not a hedge, and mayberry neither",  # whole words only
        "c": "one two three",
    })
    n = lambda col: values(out, "post_id", col)
    assert n("n_words") == {"a": 8, "b": 8, "c": 3}
    assert n("n_hyland_hedges") == {"a": 2, "b": 0, "c": 0}       # maybe + kind of
    assert n("n_hyland_boosters") == {"a": 2, "b": 0, "c": 0}     # never twice
    assert n("style_full") == {"a": "balanced", "b": "balanced", "c": "balanced"}
    assert n("hedge_rate_full")["a"] == pytest.approx(100 * 2 / 8)


def test_context_rules(spark):
    out = scored(spark, {
        "month": "In May 2016 and may 2017", "modal": "it may rain", "prep": "we talk about it", "approx": "about 20 people",
        "than": "rather than that", "adv": "rather good", "ext": "to a certain extent", "cert": "a certain view",
        "nodoubt": "there is no doubt", "idoubt": "i doubt it", "withouta": "without a doubt",
    })
    h, b = values(out, "post_id", "n_hyland_hedges"), values(out, "post_id", "n_hyland_boosters")
    assert (h["month"], h["modal"]) == (0, 1)
    assert (h["prep"], h["approx"]) == (0, 1)
    assert (h["than"], h["adv"]) == (0, 1)
    assert (h["ext"], b["ext"]) == (1, 0)            # "certain extent" is one hedge, not also a booster
    assert (h["cert"], b["cert"]) == (0, 1)
    assert (h["nodoubt"], b["nodoubt"]) == (0, 1)    # "no doubt" is one booster, not also a hedge
    assert (h["idoubt"], b["idoubt"]) == (1, 0)
    assert (h["withouta"], b["withouta"]) == (0, 0)  # not in the book as "without a doubt", and not a lone hedge either


def test_style_compares_counts(spark):
    out = scored(spark, {"h": "maybe maybe never", "c": "never always maybe never", "e": "maybe never"})
    assert values(out, "post_id", "style_full") == {"h": "hedging", "c": "certain", "e": "balanced"}


def test_term_table(spark):
    posts = spark.createDataFrame([("a", "maybe maybe never"), ("b", "Maybe kind of")], ["post_id", "post_text"])
    assert term_table(posts, "x", ["maybe", "kind of"]) == [("x", "maybe", 3, 2), ("x", "kind of", 1, 1)]


def test_term_table_merges_spaces_inside_phrases(spark):
    posts = spark.createDataFrame([("a", "in general"), ("b", "in   general and in\ngeneral")], ["post_id", "post_text"])
    assert term_table(posts, "x", ["in general"]) == [("x", "in general", 3, 2)]


def test_levels_split_at_the_median_of_the_positives(spark):
    df = spark.createDataFrame([(0.0, 0.0), (0.0, 0.0), (1.0, 5.0), (2.0, 5.0), (3.0, 5.0)], ["h", "c"])
    assert positive_median(df, "h") == 2.0
    got = with_levels(df, "h", "c", 2.0, 5.0).select("h", "hedge_level", "certain_level").collect()
    assert [(r.h, r.hedge_level) for r in got] == [(0.0, "none"), (0.0, "none"), (1.0, "low"), (2.0, "low"), (3.0, "high")]
    assert [r.certain_level for r in got] == ["none", "none", "low", "low", "low"]


def test_wilson_hand_computed():
    lo, hi = wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    lo, hi = wilson(0, 50)
    assert lo == pytest.approx(0, abs=1e-9) and 0 < hi < 0.1


def test_gap_hand_computed():
    a, b = {"rate": 0.3, "posts": 1000}, {"rate": 0.2, "posts": 1000}
    diff, lo, hi = gap(a, b)
    assert diff == pytest.approx(0.1) and (lo, hi) == pytest.approx((0.1 - 1.96 * 0.019235, 0.1 + 1.96 * 0.019235), abs=1e-4)


def test_group_rates(spark):
    df = spark.createDataFrame([("x", True), ("x", False), ("x", False), ("y", True)], ["g", "op_delta"])
    got = {r["g"]: r for r in group_rates(df, "g")}
    assert (got["x"]["posts"], got["x"]["deltas"]) == (3, 1) and got["x"]["rate"] == pytest.approx(1 / 3)
    assert got["y"]["rate"] == 1.0 and got["y"]["hi"] <= 1.0


def test_adjusted_model_finds_the_planted_effect(spark):
    rows = synthetic.make_posts(3000, seed=1)
    lists = load_lists(HYLAND)
    df = with_scores(spark.createDataFrame(
        [(r["post_id"], r["year"], r["op_delta"], r["title_only"], r["post_text"], r["topic"]) for r in rows],
        "post_id string, year int, op_delta boolean, title_only boolean, post_text string, broad_topic string"), lists)
    model = {m["term"]: m for m in adjusted_model(df, "hedge_rate_full", "certain_rate_full")}
    assert {"hedge_rate", "certain_rate", "log_words", "title_only", "intercept"} <= model.keys()
    assert any(t.startswith("year_cat=") for t in model) and any(t.startswith("broad_topic=") for t in model)
    assert model["hedge_rate"]["odds_ratio"] > 1 and model["hedge_rate"]["or_lo"] > 1
    assert model["certain_rate"]["odds_ratio"] < 1 and model["certain_rate"]["or_hi"] < 1
    assert model["title_only"]["coef"] < 0