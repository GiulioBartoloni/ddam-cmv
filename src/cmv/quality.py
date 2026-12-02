import csv
import os

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cmv.flags import count_words_udf

# Write a header and rows to a CSV file, creating its folder if needed
def write_rows(path: str, header: list[str], rows: list[tuple]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def check(table: str, name: str, rows: int, flagged: int) -> tuple[str, str, int, int, float]:
    percent = round(100 * flagged / rows, 2) if rows else 0.0
    return (table, name, rows, flagged, percent)


def count_where(df: DataFrame, condition: F.Column) -> int:
    return df.where(condition).count()


def null_checks(df: DataFrame, table: str) -> list[tuple]:
    total = df.count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first()
    return [check(table, f"null {c}", total, nulls[c] or 0) for c in df.columns]


def post_checks(flat_posts: DataFrame, flat_comments: DataFrame, posts: DataFrame, unparsed: int) -> list[tuple]:
    n = posts.count()
    body = F.trim(F.col("selftext"))
    collected = flat_comments.groupBy("post_id").agg(F.count("*").alias("collected"))
    compared = flat_posts.join(collected, "post_id", "left").withColumn("collected", F.coalesce("collected", F.lit(0)))
    rows = [
        check("lines", "unparsed lines", n + unparsed, unparsed),
        check("posts", "duplicate post_id", n, n - posts.select("post_id").distinct().count()),
        check("posts", "post body [deleted]", n, count_where(flat_posts, body == "[deleted]")),
        check("posts", "post body [removed]", n, count_where(flat_posts, body == "[removed]")),
        check("posts", "removed by flair", n, count_where(posts, F.col("removed_by") == "flair")),
        check("posts", "removed by AutoModerator notice", n, count_where(posts, F.col("removed_by") == "automod")),
        check("posts", "announcement", n, count_where(posts, F.col("announcement"))),
        check("posts", "duplicate text", n, count_where(posts, F.col("duplicate_of").isNotNull())),
        check("posts", "no usable text", n, count_where(posts, F.col("no_usable_text"))),
        check("posts", "OP deleted", n, count_where(posts, F.col("op_deleted"))),
        check("posts", "not answered", n, count_where(posts, ~F.col("answered"))),
        check("posts", "joke deltas", n, count_where(posts, F.col("joke_deltas"))),
        check("posts", "num_comments differs from comments collected", n,
              count_where(compared, F.col("num_comments") != F.col("collected"))),
    ]
    by_year = posts.groupBy("year").agg(
        F.count("*").alias("posts"),
        F.sum((F.col("removed_by") == "flair").cast("int")).alias("flair"),
        F.sum((F.col("removed_by") == "automod").cast("int")).alias("automod"),
    )
    for r in by_year.orderBy("year").collect():
        rows.append(check("posts", f"removed by flair, {r.year}", r.posts, r.flair or 0))
        rows.append(check("posts", f"removed by AutoModerator notice, {r.year}", r.posts, r.automod or 0))
    return rows


def comment_checks(flat_posts: DataFrame, comments: DataFrame) -> list[tuple]:
    n = comments.count()
    post_times = flat_posts.select("post_id", F.col("created_at").alias("post_at"))
    parent_times = comments.select(F.col("comment_id").alias("parent_id"), F.col("created_at").alias("parent_at"))
    with_times = comments.join(post_times, "post_id", "left").join(parent_times, "parent_id", "left")
    return [
        check("comments", "duplicate comment_id", n, n - comments.select("comment_id").distinct().count()),
        check("comments", "comment body [deleted]", n, count_where(comments, F.col("body_state") == "deleted")),
        check("comments", "comment body [removed]", n, count_where(comments, F.col("body_state") == "removed")),
        check("comments", "bot comments", n, count_where(comments, F.col("is_bot"))),
        check("comments", "moderator comments", n, count_where(comments, F.col("is_mod"))),
        check("comments", "comment before its post", n, count_where(with_times, F.col("created_at") < F.col("post_at"))),
        check("comments", "comment before its parent", n, count_where(with_times, F.col("created_at") < F.col("parent_at"))),
    ]


def checks(
    flat_posts: DataFrame,
    flat_comments: DataFrame,
    clean_posts: DataFrame,
    clean_comments: DataFrame,
    datasets: dict[str, DataFrame],
    unparsed: int,
) -> list[tuple]:
    rows = post_checks(flat_posts, flat_comments, clean_posts, unparsed)
    rows += comment_checks(flat_posts, clean_comments)
    rows += null_checks(flat_posts, "posts") + null_checks(flat_comments, "comments")
    n = clean_posts.count()
    rows += [check("posts", f"kept in {name}", n, df.count()) for name, df in datasets.items()]
    return rows


def distributions(clean_posts: DataFrame) -> list[tuple[str, float, float, float, float]]:
    metrics = {"post words": count_words_udf("post_text"), "real comments per post": F.col("n_comments")}
    rows = []
    for name, column in metrics.items():
        r = clean_posts.select(F.percentile(column, [0.5, 0.9, 0.99]).alias("p"), F.max(column).alias("max")).first()
        rows.append((name, *[float(x) for x in r.p], float(r.max)))
    return rows
