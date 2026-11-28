import json
from datetime import datetime, timezone

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from cmv.text import unescape_twice

POST_SCHEMA = StructType([
    StructField("id", StringType()),
    StructField("author", StringType()),
    StructField("title", StringType()),
    StructField("selftext", StringType()),
    StructField("created_utc", StringType()),
    StructField("link_flair_text", StringType()),
    StructField("distinguished", StringType()),
    StructField("stickied", BooleanType()),
    StructField("edited", StringType()),
    StructField("num_comments", LongType()),
])

COMMENT_SCHEMA = StructType([
    StructField("comment_id", StringType()),
    StructField("post_id", StringType()),
    StructField("parent_id", StringType()),
    StructField("depth", IntegerType()),
    StructField("author", StringType()),
    StructField("distinguished", StringType()),
    StructField("created_at", TimestampType()),
    StructField("body", StringType()),
    StructField("year", IntegerType()),
])


def parsed_lines(lines: DataFrame) -> DataFrame:
    return lines.select(F.from_json("value", POST_SCHEMA).alias("post")).select("post.*")


def parse_posts(lines: DataFrame) -> DataFrame:
    posts = parsed_lines(lines).where(F.col("id").isNotNull())
    posts = posts.withColumn("created_at", F.timestamp_seconds(F.col("created_utc").cast("long")))
    return posts.select(
        F.col("id").alias("post_id"),
        "author",
        "created_at",
        "title",
        "selftext",
        "link_flair_text",
        "distinguished",
        "stickied",
        "edited",
        "num_comments",
        F.year("created_at").alias("year"),
    )


def count_unparsed(lines: DataFrame) -> int:
    return parsed_lines(lines).where(F.col("id").isNull()).count()


def utc_time(seconds: str | int | None) -> datetime | None:
    if seconds is None:
        return None
    return datetime.fromtimestamp(int(seconds), timezone.utc)


def walk_comments(line: str) -> list[tuple]:
    try:
        thread = json.loads(line)
    except ValueError:
        return []
    if not isinstance(thread, dict):
        return []

    post_id = thread.get("id")
    year = utc_time(thread.get("created_utc")).year
    rows = []
    stack = [(comment, 0) for comment in reversed(thread.get("comments") or [])]
    while stack:
        comment, depth = stack.pop()
        body = comment.get("body")
        rows.append((
            "t1_" + comment["id"],
            post_id,
            comment.get("parent_id"),
            depth,
            comment.get("author"),
            comment.get("distinguished"),
            utc_time(comment.get("created_utc")),
            unescape_twice(body) if body is not None else None,
            year,
        ))
        for child in reversed(comment.get("children") or []):
            stack.append((child, depth + 1))
    return rows


def parse_comments(lines: DataFrame) -> DataFrame:
    rows = lines.rdd.map(lambda row: row.value).flatMap(walk_comments)
    return lines.sparkSession.createDataFrame(rows, COMMENT_SCHEMA)
