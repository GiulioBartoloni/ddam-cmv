import csv
from datetime import date

import numpy as np

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Each measure with its rate (numerator, denominator, scale) and the topic-wave count that weights it when averaging events
MEASURES = ("attention", "openness", "hostility", "engagement")
RATES = {"openness": ("deltas", "known", 1.0), "hostility": ("removals", "comments", 100.0), "engagement": ("comments", "posts", 1.0)}
WEIGHTS = {"attention": None, "openness": "known", "hostility": "comments", "engagement": "posts"}

# Load the news event list and check it's correctness
def read_events(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        events = [{**r, "cluster": int(r["cluster"]), "date": date.fromisoformat(r["date"])} for r in csv.DictReader(f)]
    for c in {e["cluster"] for e in events}:
        dates = sorted(e["date"] for e in events if e["cluster"] == c)
        if any((b - a).days < 14 for a, b in zip(dates, dates[1:])):
            raise ValueError(f"two events of cluster {c} are less than 14 days apart, so their waves overlap")
    return events

# Label each post relative to each news event
def tag_posts(posts: DataFrame, events: list[dict], wave_days: int = 14, margin_days: int = 28,
              window_days: int = 182) -> DataFrame:
    rows = [(e["event"], e["cluster"], e["date"], [o["date"] for o in events if o["cluster"] == e["cluster"]]) for e in events] # one row per event
    ev = posts.sparkSession.createDataFrame(rows, "event string, event_cluster int, date date, cluster_dates array<date>")
    offset = F.datediff("day", "date")
    calm = F.forall("cluster_dates", lambda d: F.abs(F.datediff(F.col("day"), d)) > margin_days) # define as calm days those that are outside the margin
    in_topic = F.col("cluster") == F.col("event_cluster")
    # Join each post with every event within +- 182 days and apply correct period
    return (posts.join(F.broadcast(ev), F.abs(offset) <= window_days)
            .where(in_topic | ~F.col("cluster").isin(list({e["cluster"] for e in events})))
            .withColumn("period", F.when(offset.between(0, wave_days - 1), "wave").when(calm, "calm"))
            .where(F.col("period").isNotNull())
            .select("post_id", "event", F.col("event_cluster").alias("cluster"), "period", in_topic.alias("in_topic")))

# Add up the tagged posts into 4 groups (cluster, event, in_topic, period) and return raw counts (number of posts, op_delta, comments and removals)
def group_stats(tagged: DataFrame) -> dict:
    rows = tagged.groupBy("cluster", "event", "in_topic", "period").agg(
        F.count("*").alias("posts"), F.count("op_delta").alias("known"),
        F.coalesce(F.sum(F.col("op_delta").cast("int")), F.lit(0)).alias("deltas"),
        F.sum("n_comments").alias("comments"), F.sum("n_rule2").alias("removals"),
    ).collect()
    return {(r.cluster, r.event, r.in_topic, r.period): {k: r[k] for k in ("posts", "known", "deltas", "comments", "removals")}
            for r in rows}

# Uses to divide deltas/known
def rate(v: dict, num: str, den: str, scale: float = 1.0):
    return scale * v[num] / v[den] if v and v[den] else None

# Compute the difference-in-differences, i.e. topic change (calm to wave) - control change
def did(g: dict, num: str, den: str, scale: float = 1.0):
    rates = {k: rate(v, num, den, scale) for k, v in g.items()}
    if None in rates.values():
        return None
    return (rates[True, "wave"] - rates[True, "calm"]) - (rates[False, "wave"] - rates[False, "calm"])

# Compute metrics from the 4 groups of raw numbers
def estimates(stats: dict) -> list[dict]:
    out = []
    for cluster, event in sorted({k[:2] for k in stats}): # one pass per event
        g = {(t, p): stats.get((cluster, event, t, p)) for t in (True, False) for p in ("wave", "calm")} # its 4 groups, None if missing
        share = {p: g[True, p]["posts"] / g[False, p]["posts"] if g[True, p] and g[False, p] else None for p in ("wave", "calm")} # topic posts per control post, in wave and in calm
        tw = g[True, "wave"] or {"posts": 0, "known": 0, "comments": 0} # topic wave counts, zeros if the wave has no topic posts
        # Count how many times the topic's share grew from calm to wave (1 = no change)
        e = {"cluster": cluster, "event": event,
             "attention": share["wave"] / share["calm"] if share["wave"] is not None and share["calm"] else None}
        for m, args in RATES.items():
            e[m], e[f"{m}_calm"] = did(g, *args), rate(g[True, "calm"], *args)  # the estimate and the topic's calm baseline
        out.append(e | {f"{w}_wave": tw[w] for w in ("posts", "known", "comments")}) # add the wave sizes, used as weights in pooled()
    return out


def pooled(per_event: list[dict]) -> list[dict]:
    out = []
    # One row per topic, then one row "all" over every event
    for c in [*sorted({e["cluster"] for e in per_event}), "all"]:
        evs = [e for e in per_event if c in ("all", e["cluster"])]
        row = {"cluster": c, "events": len(evs)}
        for key in [*MEASURES, *(f"{m}_calm" for m in RATES)]:
            weight = WEIGHTS[key.removesuffix("_calm")]
            xs = [(e[key], 1 if weight is None else e[f"{weight}_wave"]) for e in evs if e[key] is not None]
            total = sum(w for _, w in xs)
            row[key] = sum(x * w for x, w in xs) / total if total else None
        out.append(row)
    return out


def bootstrap(rows: list, n: int = 2000, seed: int = 20261202) -> tuple[dict, dict]:
    # Poisson bootstrap: each post gets a random weight from Poisson(1), so group sizes vary too (attention needs that).
    # A post gets one weight per resample, shared by every group it is in (a control post serves several events),
    # so events that share posts move together and the topic intervals aren't too narrow.
    ids = {p: i for i, p in enumerate(sorted({r[0] for r in rows}))}
    groups = {}
    for post_id, cluster, event, in_topic, period, op_delta, comments, removals in rows:
        idx, vals = groups.setdefault((cluster, event, in_topic, period), ([], []))
        idx.append(ids[post_id])
        vals.append((1, op_delta is not None, bool(op_delta), comments, removals))
    groups = {k: (np.array(idx), np.array(vals, dtype=float)) for k, (idx, vals) in sorted(groups.items())}
    rng = np.random.default_rng(seed)
    names = ("posts", "known", "deltas", "comments", "removals")
    draws_event, draws_topic = {}, {}
    for _ in range(n):
        w = rng.poisson(1, len(ids))
        per_event = estimates({k: dict(zip(names, w[idx] @ vals)) for k, (idx, vals) in groups.items()})
        for e in per_event:
            for m in MEASURES:
                draws_event.setdefault((e["cluster"], e["event"], m), []).append(e[m])
        for p in pooled(per_event):
            for m in MEASURES:
                draws_topic.setdefault((p["cluster"], m), []).append(p[m])
    return ({k: interval(v) for k, v in draws_event.items()}, {k: interval(v) for k, v in draws_topic.items()})


def interval(draws: list):
    xs = [x for x in draws if x is not None]
    return tuple(np.percentile(xs, [2.5, 97.5])) if xs else None
