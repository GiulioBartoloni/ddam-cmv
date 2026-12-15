import os

from pyspark.sql import functions as F

from cmv.certainty import (LEXICONS, MAIN, STYLES, adjusted_model, gap, group_rates, load_lists, positive_median, read_hyland,
                           term_table, with_levels, with_scores)
from cmv.config import data_path, get_spark
from cmv.quality import write_rows

HYLAND = "config/hyland_lexicon.csv"


def main():
    # Create the Spark Context and read the inputs: the OP's text from u1/posts, the label from openness/posts
    spark = get_spark("q3_certainty")
    text = spark.read.parquet(data_path("parquet", "u1", "posts")).select("post_id", "post_text")
    openness = spark.read.parquet(data_path("parquet", "openness", "posts")).select("post_id", "year", "op_delta", "title_only")
    topics = spark.read.csv("config/u1_post_topic.csv", header=True).select("post_id", "broad_topic")
    lists = load_lists(HYLAND)
    left_out = read_hyland(HYLAND)[2]
    print(f"Hyland: {len(lists['hyland_hedges'])} hedges, {len(lists['hyland_boosters'])} boosters; left out: {left_out}")

    # Checks before the analysis: one row per post, every post has a label, a text and a topic
    n_open = openness.count()
    posts = openness.join(text, "post_id", "left").join(topics, "post_id", "left").cache()
    n_joined = posts.count()
    no_text, no_topic = posts.where(F.col("post_text").isNull()).count(), posts.where(F.col("broad_topic").isNull()).count()
    no_label = posts.where(F.col("op_delta").isNull()).count()
    if n_joined != n_open or no_text or no_topic or no_label:
        raise SystemExit(f"join problem: {n_open:,} posts in openness, {n_joined:,} after the joins, "
                         f"{no_text:,} without text, {no_topic:,} without topic, {no_label:,} without label")
    print(f"posts: {n_joined:,}, OP deltas: {posts.where('op_delta').count():,}")

    # How often each term of the book matches
    terms = [row for key, words in lists.items() for row in term_table(posts, key, words)]

    # Count the words of every list, then cut the posts into groups
    scored = with_scores(posts, lists).cache()
    hedge_col, certain_col = f"hedge_rate_{MAIN}", f"certain_rate_{MAIN}"
    hedge_cut, certain_cut = positive_median(scored, hedge_col), positive_median(scored, certain_col)
    scored = with_levels(scored, hedge_col, certain_col, hedge_cut, certain_cut).cache()
    scored.drop("post_text").write.mode("overwrite").parquet(data_path("parquet", "q3", "posts"))
    print(f"cut between low and high (per 100 words): hedges {hedge_cut:.2f}, certainty words {certain_cut:.2f}")

    out = data_path("q3")
    os.makedirs(out, exist_ok=True)

    # What the lists find: every term that matches at least once, with the share of posts,
    # and the mean rate and share of posts for the lexicon
    write_rows(os.path.join(out, "lexicon_terms.csv"), ["list", "term", "n_matches", "n_posts", "share_of_posts"],
               [(k, t, m, n, n / n_joined) for k, t, m, n in terms])
    summary = []
    for name, (hedges, certain) in LEXICONS.items():
        for kind, key in (("hedge", hedges), ("certain", certain)):
            r = scored.agg(F.avg(100 * F.col(f"n_{key}") / F.col("n_words")).alias("mean_rate"),
                           F.avg((F.col(f"n_{key}") > 0).cast("int")).alias("share_any")).first()
            summary.append((name, kind, key, len(lists[key]), r.mean_rate, r.share_any))
    write_rows(os.path.join(out, "lexicon_summary.csv"), ["lexicon", "kind", "list", "n_terms", "mean_per_100_words", "share_posts_with_any"], summary)

    # Delta rate per group: the style and the levels
    rows, gaps = [], []
    for name in LEXICONS:
        g = {r[f"style_{name}"]: r for r in group_rates(scored, f"style_{name}")}
        missing = [s for s in STYLES if s not in g]
        if missing:
            raise SystemExit(f"lexicon {name}: no post has the style {missing}, so the comparison between styles can't be made")
        rows += [(name, "style", s, g[s]["posts"], g[s]["deltas"], g[s]["rate"], g[s]["lo"], g[s]["hi"]) for s in STYLES]
        for a, b in [("certain", "hedging"), ("certain", "balanced"), ("hedging", "balanced")]:
            gaps.append((name, f"{a} minus {b}", *gap(g[a], g[b])))
    for measure in ("hedge_level", "certain_level"):
        rows += [(MAIN, measure, g[measure], g["posts"], g["deltas"], g["rate"], g["lo"], g["hi"]) for g in group_rates(scored, measure)]
    write_rows(os.path.join(out, "delta_by_group.csv"), ["lexicon", "measure", "group", "posts", "deltas", "rate", "lo", "hi"], rows)
    write_rows(os.path.join(out, "style_gap.csv"), ["lexicon", "comparison", "diff", "lo", "hi"], gaps)

    # The same comparison year by year: is it stable?
    write_rows(os.path.join(out, "delta_by_year.csv"), ["lexicon", "year", "style", "posts", "deltas", "rate", "lo", "hi"],
               [(MAIN, g["year"], g[f"style_{MAIN}"], g["posts"], g["deltas"], g["rate"], g["lo"], g["hi"])
                for g in sorted(group_rates(scored, "year", f"style_{MAIN}"), key=lambda g: (g["year"], g[f"style_{MAIN}"]))])

    # The adjusted model: does the difference survive length, title-only, year and topic?
    glm = [(name, *m.values()) for name in LEXICONS
           for m in adjusted_model(scored, f"hedge_rate_{name}", f"certain_rate_{name}")]
    write_rows(os.path.join(out, "glm.csv"), ["lexicon", "term", "coef", "se", "p", "odds_ratio", "or_lo", "or_hi"], glm)

    # Print the main results
    for name in LEXICONS:
        print(f"\n{name}")
        for r in sorted((r for r in rows if r[0] == name and r[1] == "style"), key=lambda r: STYLES.index(r[2])):
            print(f"  {r[2]:9} {r[3]:6,} posts  delta rate {100 * r[5]:.1f}% [{100 * r[6]:.1f}, {100 * r[7]:.1f}]")
        for lex, comparison, diff, lo, hi in gaps:
            if lex == name and comparison.startswith("certain minus hedging"):
                print(f"  {comparison}: {100 * diff:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        for g in glm:
            if g[0] == name and g[1] in ("hedge_rate", "certain_rate"):
                print(f"  adjusted {g[1]:13} odds ratio per +1 SD {g[5]:.3f} [{g[6]:.3f}, {g[7]:.3f}] p = {g[4]:.3g}")


if __name__ == "__main__":
    main()