import sys
import os

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

COMMENTS = sys.argv[1] if len(sys.argv) > 1 else "data/parquet/clean/comments" 
KS = [1, 2, 3, 4, 5, 6, 8, 10]
WINDOW_S = 24 * 3600
OUT = "data/supervised/sup_target_check.txt"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

spark = (SparkSession.builder.master("local[*]").appName("sup_target_check")
         .config("spark.driver.memory", "6g")
         .config("spark.sql.shuffle.partitions", "48")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

out = open(OUT, "w", encoding="utf-8")


def say(s=""):
    print(s, flush=True)
    out.write(s + "\n")
    out.flush()


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


#load
FLAGS = ["is_bot", "is_mod", "is_confirmation", "is_award", "rule2_removed", "is_rule2_note"]
raw = spark.read.parquet(COMMENTS)
c = (raw.fillna(False, subset=FLAGS)
     .select("comment_id", "post_id", "parent_id", "depth", "body_state", *FLAGS,
             F.col("created_at").cast("timestamp").cast("long").alias("t"),
             F.col("rule2_note_at").cast("timestamp").cast("long").alias("t_note"))
     .cache())
n = c.count()
lo, hi = raw.agg(F.min("created_at"), F.max("created_at")).first()
say("Target check: unit = flattened sub-thread (human top-level comment + everything below it)")
say("window = 24 h from the root, sequence = non-bot comments by timestamp, sweep over k")
say(f"comments: {n}   created_at from {lo} to {hi}")
say("body_state values: " + ", ".join(f"{r['body_state']}={r['count']}" for r in
                                       c.groupBy("body_state").count().orderBy(F.desc("count")).limit(10).collect()))

#root of every comment (level by level)
base = c.select("comment_id", "parent_id").cache()
cur = c.where("depth = 0").select("comment_id", F.col("comment_id").alias("root_id")).localCheckpoint()
acc = cur
level = 0
while True:
    level += 1
    nxt = (base.join(cur.select(F.col("comment_id").alias("parent_id"), "root_id"), "parent_id")
           .select("comment_id", "root_id").localCheckpoint())
    if nxt.count() == 0:
        break
    acc = acc.union(nxt)
    cur = nxt
    if level % 20 == 0:
        acc = acc.localCheckpoint()
        say(f"  ... level {level}")
acc = acc.localCheckpoint()
m = c.join(acc, "comment_id").cache()
say(f"deepest level reached: {level - 1}   comments without a root (should be 0): {n - m.count()}")

#roots
human = ~F.col("is_bot") & ~F.col("is_rule2_note") & ~F.col("is_confirmation")
top = m.where("depth = 0")
roots = top.where(human).select("root_id", "post_id", F.col("t").alias("t0"), F.col("is_mod").alias("root_is_mod")).cache()
say()
say("== top-level comments")
say(f"top-level total: {top.count()}   bot / note / confirmation (no sub-thread): {top.where(~human).count()}")
say(f"human roots = sub-threads: {roots.count()}   of which written by a moderator: {roots.where('root_is_mod').count()}")
say(f"posts with at least one sub-thread: {roots.select('post_id').distinct().count()}")

#sequence inside the window
order = Window.partitionBy("root_id").orderBy(
    "t", F.when(F.col("comment_id") == F.col("root_id"), 0).otherwise(1), "comment_id")
seq = (m.where(~F.col("is_bot") & ~F.col("is_confirmation"))
       .join(roots.select("root_id", "t0"), "root_id")
       .where(F.col("t").between(F.col("t0"), F.col("t0") + WINDOW_S))
       .withColumn("rn", F.row_number().over(order))
       .withColumn("text_removed", F.lower(F.coalesce(F.col("body_state"), F.lit(""))).contains("remov")))


#events inside the window
def first_event(df, name):
    return (df.join(roots.select("root_id", "t0"), "root_id")
            .where(F.col("t_ev").between(F.col("t0"), F.col("t0") + WINDOW_S))
            .groupBy("root_id").agg(F.min("t_ev").alias(name)))


delta_ev = first_event(m.where("is_award").select("root_id", F.col("t").alias("t_ev")), "t_delta")
rule2_ev = first_event(m.where("rule2_removed AND t_note IS NOT NULL")
                       .select("root_id", F.col("t_note").alias("t_ev")), "t_rule2")
ev = (delta_ev.join(rule2_ev, "root_id", "full")
      .withColumn("t_first", F.least("t_delta", "t_rule2"))
      .withColumn("first_label",
                  F.when(F.col("t_rule2").isNull() | (F.col("t_delta") < F.col("t_rule2")), "delta")
                  .when(F.col("t_delta").isNull() | (F.col("t_rule2") < F.col("t_delta")), "rule2")
                  .otherwise("tie")))

# position of the first event = number of sequence comments written at or before it
pos = (seq.select("root_id", "t").join(ev.select("root_id", "t_first"), "root_id")
       .where(F.col("t") <= F.col("t_first"))
       .groupBy("root_id").agg(F.count("*").alias("pos_first")))

aggs = [F.count("*").alias("n_win"),
        F.min(F.when(F.col("text_removed"), F.col("rn"))).alias("first_removed_pos")]
aggs += [F.min(F.when(F.col("rn") == k, F.col("t"))).alias(f"tk{k}") for k in KS]
sub = (roots.join(seq.groupBy("root_id").agg(*aggs), "root_id", "left")
       .join(ev, "root_id", "left").join(pos, "root_id", "left").cache())
total = sub.count()

#length of the sub-threads
say()
say("== sub-thread length (comments in the window, root included, bots left out)")
lens = {r["n_win"]: r["count"] for r in sub.groupBy("n_win").count().collect()}
buckets = [("1 (root only)", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20+", 20, 10 ** 9)]
for name, a, b in buckets:
    cnt = sum(v for k_, v in lens.items() if a <= k_ <= b)
    say(f"  {name:14s} {cnt:>9d}  {pct(cnt, total)}")
mean_all = sub.agg(F.avg("n_win")).first()[0]
mean_rep = sub.where("n_win >= 2").agg(F.avg("n_win"), F.percentile_approx("n_win", 0.5), F.count("*")).first()
say(f"  mean length, all sub-threads: {mean_all:.2f}")
say(f"  mean length, only sub-threads with at least one reply (n_win >= 2): {mean_rep[0]:.2f}  "
    f"(median {mean_rep[1]}, count {mean_rep[2]})")

#events
say()
say("== first event inside the 24 h window (no cap yet)")
n_ev = sub.where("t_first IS NOT NULL").count()
lab = {r["first_label"]: r["count"] for r in sub.where("t_first IS NOT NULL").groupBy("first_label").count().collect()}
say(f"  sub-threads with an event: {n_ev} ({pct(n_ev, total)} of {total})")
say(f"  first event delta: {lab.get('delta', 0)}   rule 2: {lab.get('rule2', 0)}   same second: {lab.get('tie', 0)}")
both = sub.where("t_delta IS NOT NULL AND t_rule2 IS NOT NULL").count()
say(f"  sub-threads with both events in the window: {both}")

say()
say("== position of the first event in the sequence (1 = the root itself)")
posd = {r["pos_first"]: r["count"] for r in sub.where("pos_first IS NOT NULL").groupBy("pos_first").count().collect()}
cum = 0
for p in list(range(1, 11)) + [11]:
    cnt = sum(v for k_, v in posd.items() if (k_ == p if p <= 10 else k_ >= 11))
    cum += cnt
    say(f"  {('%d' % p) if p <= 10 else '11+':>4s} {cnt:>9d}  {pct(cnt, n_ev):>6s}   cumulative {pct(cum, n_ev)}")

#sweep over k
rows = []
for k in KS:
    n_win, pf, lb = F.col("n_win"), F.col("pos_first"), F.col("first_label")
    dropped = F.coalesce(pf <= k, F.lit(False))
    kept = ~dropped & (n_win >= k)
    r = sub.agg(
        F.sum(dropped.cast("int")).alias("dropped"),
        F.sum(kept.cast("int")).alias("kept"),
        F.sum((kept & (lb == "delta")).cast("int")).alias("delta"),
        F.sum((kept & (lb == "rule2")).cast("int")).alias("rule2"),
        F.sum((kept & (lb == "tie")).cast("int")).alias("tie"),
        F.countDistinct(F.when(kept, F.col("post_id"))).alias("posts"),
        F.avg(F.when(kept, n_win)).alias("mean_len"),
        F.percentile_approx(F.when(kept, (F.col(f"tk{k}") - F.col("t0")) / 3600.0), 0.5).alias("med_h"),
        F.sum((kept & F.coalesce(F.col("first_removed_pos") <= k, F.lit(False))).cast("int")).alias("rm_text"),
    ).first()
    rows.append((k, r))

say()
say(f"== sweep over k  (population = {total} sub-threads)")
say("dropped = first event among the first k comments;  short = fewer than k comments and no event (always 'neither');")
say("kept = at least k comments and no event among the first k  (this is the training population)")
say("  k | dropped (% all, % of those with events) | short (% all) |   kept (% all) |  posts | mean len kept | median h to k-th comment")
for k, r in rows:
    short = total - r["dropped"] - r["kept"]
    say(f" {k:>2d} | {r['dropped']:>8d} ({pct(r['dropped'], total):>5s}, {pct(r['dropped'], n_ev):>5s}) "
        f"| {short:>8d} ({pct(short, total):>5s}) | {r['kept']:>8d} ({pct(r['kept'], total):>5s}) "
        f"| {r['posts']:>6d} | {r['mean_len'] or 0:>13.2f} | {r['med_h'] if r['med_h'] is not None else float('nan'):>8.2f}")

say()
say("== class balance of the kept sub-threads (label = first event in the window, after the first k comments)")
say("  k |      delta |     rule 2 |    neither |  tie | kept with a removed text among the first k")
for k, r in rows:
    nei = r["kept"] - r["delta"] - r["rule2"] - r["tie"]
    say(f" {k:>2d} | {r['delta']:>7d} {pct(r['delta'], r['kept']):>6s} | {r['rule2']:>7d} {pct(r['rule2'], r['kept']):>6s} "
        f"| {nei:>7d} {pct(nei, r['kept']):>6s} | {r['tie']:>4d} | {r['rm_text']:>6d} ({pct(r['rm_text'], r['kept'])})")

say()
say("Notes: 'short' sub-threads would have fewer than k comments to read. Events in the window are counted up to 24 h from the root.")
out.close()
spark.stop()