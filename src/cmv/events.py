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
