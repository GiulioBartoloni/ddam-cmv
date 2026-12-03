import os
from datetime import timedelta

from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.describe import read_topics
from cmv.events import MEASURES, RATES, bootstrap, estimates, group_stats, pooled, read_events, tag_posts
from cmv.quality import write_rows

WEEKS = 8


def with_intervals(row: dict, ci: dict, key: tuple) -> list:
    out = []
    for m in MEASURES:
        lo, hi = ci[key + (m,)] or (None, None)
        out += [row[m], lo, hi]
    return out


def main():
    # Read the inputs: every post with its day, cluster, comment counts and (if the OP is known) its delta label
    spark = get_spark("q2_events")
    events = read_events("config/q2_events.csv")
    names = {t["cluster"]: t["name"] for t in read_topics("config/u1_topics.csv") if t["cluster"] in {e["cluster"] for e in events}}
    posts = (spark.read.parquet(data_path("parquet", "hostility", "posts"))
             .select("post_id", F.to_date("created_at").alias("day"), "n_comments", "n_rule2")
             .join(spark.read.csv("config/u1_post_topic.csv", header=True, inferSchema=True).select("post_id", "cluster"), "post_id")
             .join(spark.read.parquet(data_path("parquet", "openness", "posts")).select("post_id", "op_delta"), "post_id", "left"))

    # Tag posts with event, period and group, then compute the point estimates and the bootstrap intervals
    tagged = tag_posts(posts.select("post_id", "day", "cluster"), events).join(posts.drop("day", "cluster"), "post_id").cache()
    stats = group_stats(tagged)
    per_event = estimates(stats)
    # Every CMV post on each event's wave and calm days, for the topic-share figure: with a cluster no event has,
    # tag_posts keeps every post as control, so these counts cover exactly the days of the analysis
    everyone = tag_posts(posts.select("post_id", "day").withColumn("cluster", F.lit(-1)), events)
    all_posts = {(r.cluster, r.event, r.period): r["count"] for r in everyone.groupBy("cluster", "event", "period").count().collect()}
    rows = (tagged.orderBy("cluster", "event", "post_id")
            .select("post_id", "cluster", "event", "in_topic", "period", "op_delta", "n_comments", "n_rule2").collect())
    ci_event, ci_all = bootstrap(rows)

    # Step 1: did activity change? An event spikes if its attention interval is entirely above 1.
    # Step 2: when it did, did the discussion change? The main per-topic results use the spiking events only;
    # the same results over all events are the robustness check.
    spikes = {(e["cluster"], e["event"]) for e in per_event if ci_event[e["cluster"], e["event"], "attention"][0] > 1}
    per_topic = pooled([e for e in per_event if (e["cluster"], e["event"]) in spikes])
    _, ci_topic = bootstrap([r for r in rows if (r.cluster, r.event) in spikes])

    # Write the two tables
    out = data_path("q2")
    dates = {(e["cluster"], e["event"]): e["date"] for e in events}
    header = [f"{m}{s}" for m in MEASURES for s in ("", "_lo", "_hi")]
    baselines = [f"{m}_calm" for m in RATES]
    write_rows(os.path.join(out, "per_event.csv"), ["cluster", "topic", "event", "date", "spike", *header, *baselines, "posts_wave", "known_wave", "comments_wave",
                                                     "posts_calm", "control_posts_calm", "all_posts_wave", "all_posts_calm"],
               [[e["cluster"], names[e["cluster"]], e["event"], dates[e["cluster"], e["event"]], (e["cluster"], e["event"]) in spikes,
                 *with_intervals(e, ci_event, (e["cluster"], e["event"])), *[e[b] for b in baselines],
                 e["posts_wave"], e["known_wave"], e["comments_wave"], stats[e["cluster"], e["event"], True, "calm"]["posts"],
                 stats[e["cluster"], e["event"], False, "calm"]["posts"], all_posts[e["cluster"], e["event"], "wave"],
                 all_posts[e["cluster"], e["event"], "calm"]] for e in per_event])
    for name, topics, ci in [("per_topic.csv", per_topic, ci_topic), ("per_topic_all_events.csv", pooled(per_event), ci_all)]:
        write_rows(os.path.join(out, name), ["cluster", "topic", "events", *header, *baselines],
                   [[p["cluster"], names.get(p["cluster"], "All topics"), p["events"], *with_intervals(p, ci, (p["cluster"],)),
                     *[p[b] for b in baselines]] for p in topics])

    # Topic and control posts per week, from 8 weeks before to 8 weeks after each event, for the wave-shape figure.
    # Every post is compared with all 39 events (a broadcast join on a date condition), which is cheap at this size.
    ev = spark.createDataFrame([(e["cluster"], e["event"], e["date"]) for e in events], "event_cluster int, event string, date date")
    weekly = (posts.join(F.broadcast(ev), F.abs(F.datediff("day", "date")) <= 7 * (WEEKS + 1))
              .withColumn("week", F.floor(F.datediff("day", "date") / 7).cast("int"))
              .where(F.col("week").between(-WEEKS, WEEKS))
              .groupBy("event_cluster", "event", "date", "week")
              .agg(F.sum((F.col("cluster") == F.col("event_cluster")).cast("int")).alias("topic"),
                   F.sum((~F.col("cluster").isin(list(names))).cast("int")).alias("control"))
              .collect())
    # A week is complete if all its 7 days are inside the data, so a cut week is not read as a dip
    first, last = posts.agg(F.min("day"), F.max("day")).first()
    write_rows(os.path.join(out, "weekly.csv"), ["cluster", "event", "week", "topic", "control", "complete"],
               [[r.event_cluster, r.event, r.week, r.topic, r.control,
                 first <= r.date + timedelta(weeks=r.week) and r.date + timedelta(weeks=r.week, days=6) <= last] for r in sorted(weekly)])

    print(f"tagged rows: {len(rows):,}, events: {len(per_event)}, spiking events: {len(spikes)}")
    for p in per_topic:
        c = p["cluster"]
        print(f"{names.get(c, 'All topics')}: " + "  ".join(f"{m} {p[m]:+.3f} [{ci_topic[c, m][0]:+.3f}, {ci_topic[c, m][1]:+.3f}]" for m in MEASURES)
              + "  calm: " + "  ".join(f"{b} {p[b]:.3f}" for b in baselines))


if __name__ == "__main__":
    main()
