import csv
from datetime import date

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def read_events(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        events = [{**r, "cluster": int(r["cluster"]), "date": date.fromisoformat(r["date"])} for r in csv.DictReader(f)]
    for c in {e["cluster"] for e in events}:
        dates = sorted(e["date"] for e in events if e["cluster"] == c)
        if any((b - a).days < 14 for a, b in zip(dates, dates[1:])):
            raise ValueError(f"two events of cluster {c} are less than 14 days apart, so their waves overlap")
    return events


def tag_posts(posts: DataFrame, events: list[dict], wave_days: int = 14, margin_days: int = 28,
              window_days: int = 182) -> DataFrame:
    rows = [(e["event"], e["cluster"], e["date"], [o["date"] for o in events if o["cluster"] == e["cluster"]])
            for e in events]
    ev = posts.sparkSession.createDataFrame(rows, "event string, event_cluster int, date date, cluster_dates array<date>")
    offset = F.datediff("day", "date")
    calm = F.forall("cluster_dates", lambda d: F.abs(F.datediff(F.col("day"), d)) > margin_days)
    in_topic = F.col("cluster") == F.col("event_cluster")
    return (posts.join(F.broadcast(ev), F.abs(offset) <= window_days)
            .where(in_topic | ~F.col("cluster").isin(list({e["cluster"] for e in events})))
            .withColumn("period", F.when(offset.between(0, wave_days - 1), "wave").when(calm, "calm"))
            .where(F.col("period").isNotNull())
            .select("post_id", "event", F.col("event_cluster").alias("cluster"), "period", in_topic.alias("in_topic")))


def group_stats(tagged: DataFrame) -> dict:
    rows = tagged.groupBy("cluster", "event", "in_topic", "period").agg(
        F.count("*").alias("posts"), F.count("op_delta").alias("known"),
        F.coalesce(F.sum(F.col("op_delta").cast("int")), F.lit(0)).alias("deltas"),
        F.sum("n_comments").alias("comments"), F.sum("n_rule2").alias("removals"),
    ).collect()
    return {(r.cluster, r.event, r.in_topic, r.period): {k: r[k] for k in ("posts", "known", "deltas", "comments", "removals")}
            for r in rows}


def did(g: dict, num: str, den: str, scale: float = 1.0):
    rates = {k: scale * v[num] / v[den] if v and v[den] else None for k, v in g.items()}
    if None in rates.values():
        return None
    return (rates[True, "wave"] - rates[True, "calm"]) - (rates[False, "wave"] - rates[False, "calm"])


def estimates(stats: dict) -> list[dict]:
    out = []
    for cluster, event in sorted({k[:2] for k in stats}):
        g = {(t, p): stats.get((cluster, event, t, p)) for t in (True, False) for p in ("wave", "calm")}
        share = {p: g[True, p]["posts"] / g[False, p]["posts"] if g[True, p] and g[False, p] else None for p in ("wave", "calm")}
        tw = g[True, "wave"] or {"known": 0, "comments": 0}
        out.append({"cluster": cluster, "event": event,
                    "attention": share["wave"] / share["calm"] if share["wave"] is not None and share["calm"] else None,
                    "openness": did(g, "deltas", "known"), "hostility": did(g, "removals", "comments", 100.0),
                    "known_wave": tw["known"], "comments_wave": tw["comments"]})
    return out


def pooled(per_event: list[dict]) -> list[dict]:
    out = []
    for c in sorted({e["cluster"] for e in per_event}):
        evs = [e for e in per_event if e["cluster"] == c]
        row = {"cluster": c, "events": len(evs)}
        for measure, weight in [("attention", None), ("openness", "known_wave"), ("hostility", "comments_wave")]:
            xs = [(e[measure], 1 if weight is None else e[weight]) for e in evs if e[measure] is not None]
            total = sum(w for _, w in xs)
            row[measure] = sum(x * w for x, w in xs) / total if total else None
        out.append(row)
    return out
