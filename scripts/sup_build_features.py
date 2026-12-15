import sys
from functools import reduce

from pyspark.sql import SparkSession, functions as F, Window

COMMENTS = sys.argv[1] if len(sys.argv) > 1 else "data/parquet/clean/comments"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/parquet/supervised/subthreads_k3"
REPORT = "data/supervised/sup_features_check.txt"
K = 3
WINDOW_S = 24 * 3600

# numbers printed by sup_target_check.py (k = 3), to compare with this run
PREVIOUS = {"sub-threads": 665880, "dropped": 14944, "short": 418825, "kept": 232111,
            "delta": 13643, "rule 2": 5284, "neither": 213184}

spark = (SparkSession.builder.appName("sup_build_features")
         .config("spark.driver.memory", "6g")
         .config("spark.sql.shuffle.partitions", "48")
         .config("spark.sql.session.timeZone", "UTC")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

lines = []


def say(s=""):
    print(s)
    lines.append(s)


FLAGS = ["is_op", "is_bot", "is_mod", "author_deleted", "is_award",
         "is_confirmation", "is_rule2_note", "rule2_removed"]

c = (spark.read.parquet(COMMENTS)
     .select("comment_id", "post_id", "parent_id", "depth", "author", "created_at",
             "body", "body_state", "rule2_note_at", *FLAGS))
for f in FLAGS:
    c = c.withColumn(f, F.coalesce(F.col(f).cast("boolean"), F.lit(False)))
c = (c.withColumn("ts", F.col("created_at").cast("timestamp").cast("long"))
      .withColumn("note_ts", F.col("rule2_note_at").cast("timestamp").cast("long")))


# same idea as sup_target_check.py: propagate root_id along parent_id, one depth level at a time
base = c.select("comment_id", "parent_id", "depth")
max_depth = base.agg(F.max("depth")).first()[0]
level = (base.filter(F.col("depth") == 0)
         .select("comment_id", F.col("comment_id").alias("root_id"))
         .localCheckpoint())
levels = [level]
for d in range(1, max_depth + 1):
    parents = levels[-1].select(F.col("comment_id").alias("parent_id"), "root_id")
    level = (base.filter(F.col("depth") == d)
             .join(parents, "parent_id")
             .select("comment_id", "root_id")
             .localCheckpoint())
    levels.append(level)
root_of = reduce(lambda a, b: a.union(b), levels).localCheckpoint()


# top-level, written by a person (human moderators are allowed); bots, Rule 2 notes and
# DeltaBot confirmations do not open a sub-thread
roots = (c.filter((F.col("depth") == 0) & ~F.col("is_bot")
                  & ~F.col("is_rule2_note") & ~F.col("is_confirmation"))
         .select(F.col("comment_id").alias("root_id"), "post_id",
                 F.col("ts").alias("root_ts"),
                 F.col("is_mod").alias("root_is_mod"),
                 F.when(~F.col("author_deleted"), F.col("author")).alias("root_author")))

# position of the root among the valid roots of the same post (only roots written before it)
w_roots = Window.partitionBy("post_id").orderBy("root_ts", "root_id")
roots = roots.withColumn("root_rank", F.row_number().over(w_roots))

#comments inside the window
cm = (c.select("comment_id", "parent_id", "ts", "note_ts", "depth", "author", "is_op", "is_bot", "is_mod",
               "author_deleted", "is_award", "is_confirmation", "is_rule2_note", "rule2_removed")
      .join(root_of, "comment_id")
      .join(roots.select("root_id", "root_ts"), "root_id")
      .filter((F.col("ts") >= F.col("root_ts")) & (F.col("ts") <= F.col("root_ts") + WINDOW_S)))

#sequence = non-bot comments (a DeltaBot confirmation is a bot comment as well)
seq = cm.filter(~F.col("is_bot") & ~F.col("is_confirmation")).cache()


# delta: time of the comment that awards it (anybody);  rule 2: time of the moderator's note
ev = (cm.groupBy("root_id")
      .agg(F.min(F.when(F.col("is_award"), F.col("ts"))).alias("delta_t"),
           F.min(F.when(F.col("rule2_removed")
                        & (F.col("note_ts") <= F.col("root_ts") + WINDOW_S),
                        F.col("note_ts"))).alias("r2_t")))
ev = (ev.withColumn("event_t", F.least("delta_t", "r2_t"))
        .withColumn("event_type",
                    F.when(F.col("delta_t").isNull() & F.col("r2_t").isNull(), "neither")
                     .when(F.col("r2_t").isNull() | (F.col("delta_t") < F.col("r2_t")), "delta")
                     .when(F.col("delta_t").isNull() | (F.col("r2_t") < F.col("delta_t")), "rule2")
                     .otherwise("tie")))

# position of the first event = number of sequence comments written up to that instant
pos = (seq.join(ev.select("root_id", "event_t"), "root_id")
       .filter(F.col("event_t").isNotNull() & (F.col("ts") <= F.col("event_t")))
       .groupBy("root_id").agg(F.count("*").alias("event_pos")))

n_win = seq.groupBy("root_id").agg(F.count("*").alias("n_win"))

#post year and split
post_year = (c.groupBy("post_id").agg(F.min("ts").alias("post_ts"))
             .withColumn("post_year", F.year(F.col("post_ts").cast("timestamp")))
             .withColumn("split", F.when(F.col("post_year") >= 2017, "test")
                                   .when(F.col("post_year") == 2016, "val")
                                   .otherwise("train"))
             .select("post_id", "post_year", "split"))

st = (roots.join(n_win, "root_id", "left")
      .join(ev, "root_id", "left")
      .join(pos, "root_id", "left")
      .join(post_year, "post_id", "left")
      .withColumn("population",
                  F.when(F.col("event_pos") <= K, "dropped")
                   .when((F.col("n_win") < K) & F.col("event_t").isNull(), "short")
                   .otherwise("kept"))
      .cache())

say("Supervised table, k = %d, window = 24 h" % K)
say("comments file: %s" % COMMENTS)
say("")

pop = dict((r["population"], r["count"]) for r in st.groupBy("population").count().collect())
kept_cls = dict((r["event_type"], r["count"]) for r in
                st.filter(F.col("population") == "kept").groupBy("event_type").count().collect())
n_st = st.count()
n_posts_st = st.select("post_id").distinct().count()

say("== population")
say("sub-threads: %d  in %d posts" % (n_st, n_posts_st))
say("dropped (event among the first %d comments): %d" % (K, pop.get("dropped", 0)))
say("short (fewer than %d comments, no event):    %d" % (K, pop.get("short", 0)))
say("kept:                                       %d" % pop.get("kept", 0))
say("")

say("== comparison with the previous run (sup_target_check.txt)")
now = {"sub-threads": n_st, "dropped": pop.get("dropped", 0), "short": pop.get("short", 0),
       "kept": pop.get("kept", 0), "delta": kept_cls.get("delta", 0),
       "rule 2": kept_cls.get("rule2", 0), "neither": kept_cls.get("neither", 0)}
for name in ["sub-threads", "dropped", "short", "kept", "delta", "rule 2", "neither"]:
    say("  %-12s now %8d   before %8d   diff %+d" % (name, now[name], PREVIOUS[name],
                                                      now[name] - PREVIOUS[name]))
say("  ties between delta and rule 2 (kept): %d" % kept_cls.get("tie", 0))
say("")

kept = (st.filter((F.col("population") == "kept") & (F.col("event_type") != "tie"))
        .withColumn("label", F.when(F.col("event_type") == "delta", 1.0)
                              .when(F.col("event_type") == "rule2", 2.0)
                              .otherwise(0.0))
        .select("root_id", "post_id", "root_ts", "root_is_mod", "root_rank",
                "post_year", "split", "label"))

#features from the first k comments
w_seq = Window.partitionBy("root_id").orderBy("ts", "comment_id")
first_k = (seq.join(kept.select("root_id"), "root_id")
           .withColumn("rk", F.row_number().over(w_seq))
           .filter(F.col("rk") <= K)
           .join(roots.select("root_id", "root_author"), "root_id")
           .join(c.select("comment_id", "body", "body_state"), "comment_id"))

# removed / deleted text is treated as empty (it could reveal the label)
first_k = (first_k
           .withColumn("txt", F.when(F.col("body_state") == "text", F.col("body")).otherwise(F.lit("")))
           .withColumn("txt", F.coalesce(F.col("txt"), F.lit(""))))

aggs = [
    F.countDistinct(F.when(~F.col("author_deleted"), F.col("author"))).alias("n_authors"),
    F.sum(F.col("is_op").cast("int")).alias("n_op"),
    F.sum(F.col("is_mod").cast("int")).alias("n_mod"),
    F.max("depth").alias("max_depth"),
    # who answers whom (comments 2..K only; the root has rk = 1)
    F.max(F.when((F.col("rk") > 1) & F.col("is_op") & (F.col("parent_id") == F.col("root_id")), 1)
          .otherwise(0)).alias("op_replied_to_root"),
    F.max(F.when((F.col("rk") > 1) & ~F.col("author_deleted") & (F.col("author") == F.col("root_author")), 1)
          .otherwise(0)).alias("root_author_replied"),
    F.sum(F.when((F.col("rk") > 1) & (F.col("parent_id") == F.col("root_id")), 1)
          .otherwise(0)).alias("n_direct_replies"),
    F.sum(F.length("txt")).alias("n_chars"),
    F.sum(F.regexp_count("txt", F.lit(r"\?"))).alias("n_questions"),
    F.sum(F.regexp_count("txt", F.lit(r"https?://"))).alias("n_urls"),
    F.max(F.when(F.col("rk") == 2, F.col("ts"))).alias("ts2"),
    F.max(F.when(F.col("rk") == 3, F.col("ts"))).alias("ts3"),
    F.max("root_ts").alias("root_ts_k"),
]
for i in range(1, K + 1):
    aggs.append(F.max(F.when(F.col("rk") == i, F.col("txt"))).alias("txt%d" % i))
fk = first_k.groupBy("root_id").agg(*aggs)

feat = (kept.join(fk, "root_id")
        .withColumn("t2_h", (F.col("ts2") - F.col("root_ts")) / 3600.0)
        .withColumn("t3_h", (F.col("ts3") - F.col("root_ts")) / 3600.0)
        .withColumn("gap_h", F.col("t3_h") - F.col("t2_h"))
        .withColumn("root_hour", F.hour(F.col("root_ts").cast("timestamp")))
        .withColumn("root_dow", F.dayofweek(F.col("root_ts").cast("timestamp")))
        .withColumn("root_is_mod", F.col("root_is_mod").cast("int"))
        .withColumn("text", F.concat_ws(" ", *[F.col("txt%d" % i) for i in range(1, K + 1)])))

COLS = ["root_id", "post_id", "split", "post_year", "label",
        # configuration A: structure
        "t2_h", "t3_h", "gap_h", "n_authors", "n_op", "n_mod", "max_depth",
        "op_replied_to_root", "root_author_replied", "n_direct_replies",
        "root_hour", "root_dow", "root_is_mod", "root_rank",
        # configuration T: language
        "n_chars", "n_questions", "n_urls", "text"]
feat = feat.select(*COLS)
feat.write.mode("overwrite").parquet(OUT)
feat = spark.read.parquet(OUT).cache()
say("table written to %s  (%d rows)" % (OUT, feat.count()))
say("")

#checks
say("== by year of the post (label of the kept sub-threads)")
say("  year |  split |   kept |  posts |   delta |  rule 2 |  neither | delta % | rule 2 %")
rows = (feat.groupBy("post_year", "split")
        .agg(F.count("*").alias("n"), F.countDistinct("post_id").alias("posts"),
             F.sum((F.col("label") == 1.0).cast("int")).alias("d"),
             F.sum((F.col("label") == 2.0).cast("int")).alias("r"),
             F.sum((F.col("label") == 0.0).cast("int")).alias("z"))
        .orderBy("post_year").collect())
for r in rows:
    say("  %d | %6s | %6d | %6d | %7d | %7d | %8d | %6.1f%% | %6.1f%%" % (
        r["post_year"], r["split"], r["n"], r["posts"], r["d"], r["r"], r["z"],
        100.0 * r["d"] / r["n"], 100.0 * r["r"] / r["n"]))
say("")

say("== by split")
say("  split |   kept |  posts |   delta |  rule 2 |  neither")
rows = (feat.groupBy("split")
        .agg(F.count("*").alias("n"), F.countDistinct("post_id").alias("posts"),
             F.sum((F.col("label") == 1.0).cast("int")).alias("d"),
             F.sum((F.col("label") == 2.0).cast("int")).alias("r"),
             F.sum((F.col("label") == 0.0).cast("int")).alias("z"))
        .orderBy("split").collect())
for r in rows:
    say("  %5s | %6d | %6d | %7d | %7d | %8d" % (r["split"], r["n"], r["posts"], r["d"], r["r"], r["z"]))
n_both = (feat.groupBy("post_id").agg(F.countDistinct("split").alias("s"))
          .filter(F.col("s") > 1).count())
say("posts that appear in more than one split (must be 0): %d" % n_both)
say("")

say("== null counts of the features (must be 0)")
num_cols = ["t2_h", "t3_h", "gap_h", "n_authors", "n_op", "n_mod", "max_depth",
            "op_replied_to_root", "root_author_replied", "n_direct_replies", "root_hour",
            "root_dow", "root_is_mod", "root_rank", "n_chars", "n_questions", "n_urls"]
nulls = feat.select([F.sum(F.col(x).isNull().cast("int")).alias(x) for x in num_cols]).first()
say("  " + "  ".join("%s=%d" % (x, nulls[x]) for x in num_cols))
say("  empty text (all three comments removed or deleted): %d" %
    feat.filter(F.length(F.trim("text")) == 0).count())
say("")

say("== mean of each feature by class (train + val + test together)")
say("  label | " + " | ".join("%10s" % x[:10] for x in num_cols))
rows = feat.groupBy("label").agg(*[F.avg(x).alias(x) for x in num_cols]).orderBy("label").collect()
names = {0.0: "neither", 1.0: "delta", 2.0: "rule 2"}
for r in rows:
    say("  %7s | " % names[r["label"]] + " | ".join("%10.2f" % r[x] for x in num_cols))
say("")
say("Notes: ordering of comments with the same second is by comment_id; removed / deleted text is empty;")
say("the Hyland hedge / booster counts and the n-grams are computed later, in sup_model.py, from the 'text' column.")

with open(REPORT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("report written to", REPORT)
spark.stop()