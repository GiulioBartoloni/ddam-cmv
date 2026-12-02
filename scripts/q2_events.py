import os
from datetime import timedelta

import matplotlib.pyplot as plt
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


def plot_weekly(weekly: list, names: dict, dates: dict, last, path: str) -> None:
    clusters = sorted(names)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, c in zip(axes.flat, clusters):
        for event in sorted({r.event for r in weekly if r.cluster == c}):
            counts = {r.week: r["count"] for r in weekly if r.cluster == c and r.event == event}
            # Weeks not fully inside the data are left blank, not drawn as a dip
            ys = [counts.get(w, 0) if dates[c, event] + timedelta(weeks=w, days=6) <= last else None for w in range(-WEEKS, WEEKS + 1)]
            ax.plot(range(-WEEKS, WEEKS + 1), ys, lw=1.2, label=event)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_title(names[c], fontsize=10)
        ax.legend(fontsize=6, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("weeks from the event")
    for ax in axes[:, 0]:
        ax.set_ylabel("topic posts per week")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_topics(per_topic: list, ci: dict, names: dict, path: str) -> None:
    titles = {"attention": "Attention (topic share, wave / calm)", "openness": "Openness (delta rate, DiD)",
              "hostility": "Hostility (Rule-2 per 100 comments, DiD)", "engagement": "Engagement (comments per post, DiD)"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, m in zip(axes, MEASURES):
        for i, p in enumerate(per_topic):
            lo, hi = ci[p["cluster"], m]
            ax.plot([lo, hi], [i, i], color="0.4", lw=1.5)
            ax.plot(p[m], i, "o", color="0.1", ms=5)
        ax.axvline(1 if m == "attention" else 0, color="0.6", lw=0.8)
        ax.set_title(titles[m], fontsize=10)
    axes[0].set_yticks(range(len(per_topic)), [names.get(p["cluster"], "All topics") for p in per_topic])
    fig.tight_layout()
    fig.savefig(path, dpi=150)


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
    per_event = estimates(group_stats(tagged))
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
    write_rows(os.path.join(out, "per_event.csv"), ["cluster", "topic", "event", "date", "spike", *header, *baselines, "posts_wave", "known_wave", "comments_wave"],
               [[e["cluster"], names[e["cluster"]], e["event"], dates[e["cluster"], e["event"]], (e["cluster"], e["event"]) in spikes,
                 *with_intervals(e, ci_event, (e["cluster"], e["event"])), *[e[b] for b in baselines],
                 e["posts_wave"], e["known_wave"], e["comments_wave"]] for e in per_event])
    for name, topics, ci in [("per_topic.csv", per_topic, ci_topic), ("per_topic_all_events.csv", pooled(per_event), ci_all)]:
        write_rows(os.path.join(out, name), ["cluster", "topic", "events", *header, *baselines],
                   [[p["cluster"], names.get(p["cluster"], "All topics"), p["events"], *with_intervals(p, ci, (p["cluster"],)),
                     *[p[b] for b in baselines]] for p in topics])

    # Weekly topic posts from 8 weeks before to 8 weeks after each event (counts, for the attention figure)
    ev = spark.createDataFrame([(e["cluster"], e["event"], e["date"]) for e in events], "cluster int, event string, date date")
    weekly = (posts.join(F.broadcast(ev), "cluster")
              .withColumn("week", F.floor(F.datediff("day", "date") / 7).cast("int"))
              .where(F.col("week").between(-WEEKS, WEEKS)).groupBy("cluster", "event", "week").count().collect())
    plot_weekly(weekly, names, dates, posts.agg(F.max("day")).first()[0], os.path.join(out, "weekly.png"))
    plot_topics(per_topic, ci_topic, names, os.path.join(out, "topics.png"))

    print(f"tagged rows: {len(rows):,}, events: {len(per_event)}, spiking events: {len(spikes)}")
    for p in per_topic:
        c = p["cluster"]
        print(f"{names.get(c, 'All topics')}: " + "  ".join(f"{m} {p[m]:+.3f} [{ci_topic[c, m][0]:+.3f}, {ci_topic[c, m][1]:+.3f}]" for m in MEASURES)
              + "  calm: " + "  ".join(f"{b} {p[b]:.3f}" for b in baselines))


if __name__ == "__main__":
    main()
