import time

from pyspark.sql import functions as F

from cmv.clean import build_clean
from cmv.config import data_path, get_spark
from cmv.flags import announcement_candidates, op_award_threads, read_exclusions, repeat_award_threads
from cmv.quality import write_rows

FLAGS = ["removed", "announcement", "joke_deltas", "no_usable_text", "op_deleted", "answered", "title_only", "was_edited"]
REDDIT = "https://www.reddit.com/r/changemyview/comments/"


def link(post_id, comment_id=None):
    parts = [F.lit(REDDIT), F.substring(post_id, 4, 100), F.lit("/")]
    if comment_id:
        parts += [F.lit("_/"), F.substring(comment_id, 4, 100), F.lit("/")]
    return F.concat(*parts)


def write_by_year(df, path):
    df.repartition("year").write.mode("overwrite").partitionBy("year").parquet(path)


def write_list(df, name):
    rows = [tuple(row) for row in df.collect()]
    write_rows(data_path("quality", name), df.columns, rows)
    print(f"{name}: {len(rows)} rows")


def main():
    spark = get_spark("02_clean")
    start = time.time()
    flat_posts = spark.read.parquet(data_path("parquet", "flat", "posts"))
    flat_comments = spark.read.parquet(data_path("parquet", "flat", "comments"))
    exclusions = read_exclusions(spark, "config/exclusions.csv")

    posts, comments = build_clean(flat_posts, flat_comments, exclusions)
    write_by_year(posts, data_path("parquet", "clean", "posts"))
    write_by_year(comments, data_path("parquet", "clean", "comments"))

    posts = spark.read.parquet(data_path("parquet", "clean", "posts"))
    comments = spark.read.parquet(data_path("parquet", "clean", "comments"))
    write_list(
        announcement_candidates(flat_posts).withColumn("link", link("post_id")).orderBy("created_at"),
        "announcement_candidates.csv",
    )
    write_list(
        repeat_award_threads(comments).withColumn("link", link("post_id", "receiver_id")).orderBy(F.desc("n_awards"), "post_id"),
        "repeat_award_threads.csv",
    )
    write_list(
        op_award_threads(comments).withColumn("link", link("post_id")).orderBy(F.desc("share"), "post_id"),
        "op_award_threads.csv",
    )
    groups = posts.where(F.col("duplicate_of").isNotNull()).select(F.col("duplicate_of").alias("kept")).distinct()
    members = posts.join(groups, (posts.post_id == groups.kept) | (posts.duplicate_of == groups.kept))
    write_list(members.select("kept", "post_id", "created_at").orderBy("kept", "created_at"), "duplicate_groups.csv")

    print("posts:", posts.count(), "| comments:", comments.count())
    print(posts.select([F.sum(F.col(flag).cast("int")).alias(flag) for flag in FLAGS]).first().asDict())
    posts.groupBy("removed_by").count().orderBy("removed_by").show()
    print("duplicates:", posts.where(F.col("duplicate_of").isNotNull()).count())
    base = posts.where(~F.col("removed") & ~F.col("op_deleted") & F.col("answered"))
    print("openness base before the new exclusions:", base.count(), "| op_delta true:", base.where("op_delta").count())
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
