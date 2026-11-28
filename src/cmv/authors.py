from pyspark.sql import DataFrame
from pyspark.sql import functions as F

BOTS = r"(?i)bot$|^automoderator$|^totesmessenger$|^subredditreports$"


def is_deleted(col: str) -> F.Column:
    return F.col(col).isNull() | (F.col(col) == "[deleted]")


def mark_authors(posts: DataFrame, comments: DataFrame) -> tuple[DataFrame, DataFrame]:
    posts = posts.withColumn("op_deleted", is_deleted("author"))
    ops = posts.select("post_id", F.col("author").alias("op_author"), "op_deleted")

    marked = comments.join(ops, "post_id", "left").select(
        *comments.columns,
        (~F.col("op_deleted") & (F.col("author") == F.col("op_author"))).alias("is_op"),
        F.coalesce(F.col("author").rlike(BOTS), F.lit(False)).alias("is_bot"),
        F.coalesce(F.col("distinguished") == "moderator", F.lit(False)).alias("is_mod"),
        is_deleted("author").alias("author_deleted"),
        "op_deleted",
    )
    return posts, marked


def null_deleted_authors(df: DataFrame) -> DataFrame:
    return df.withColumn("author", F.when(is_deleted("author"), None).otherwise(F.col("author")))
