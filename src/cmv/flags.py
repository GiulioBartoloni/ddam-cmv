from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType

from cmv.text import clean_body, clean_post_text, count_words

ANNOUNCEMENT_TITLE = (
    r"(?i)^\s*([\[(]?\s*(mod post|meta|announcement)\b"
    r"|tcmv tuesday|(it's )?fresh topic friday|weekly discussion thread|daily discussion thread)"
)

post_text_udf = F.udf(clean_post_text, StringType(), useArrow=False)
clean_body_udf = F.udf(clean_body, StringType(), useArrow=False)
count_words_udf = F.udf(count_words, IntegerType(), useArrow=False)


def read_exclusions(spark: SparkSession, path: str) -> DataFrame:
    return spark.read.csv(path, header=True, schema="post_id string, reason string, note string")


def excluded_for(exclusions: DataFrame, reason: str) -> DataFrame:
    ids = exclusions.where(F.col("reason") == reason).select("post_id").distinct()
    return F.broadcast(ids.withColumn(reason, F.lit(True)))


def automod_removed(comments: DataFrame) -> DataFrame:
    notices = comments.where(
        (F.col("depth") == 0)
        & (F.col("author") == "AutoModerator")
        & F.lower(F.col("body")).contains("automatically removed")
    )
    return notices.select("post_id").distinct().withColumn("automod_notice", F.lit(True))


def post_flags(posts: DataFrame, comments: DataFrame, exclusions: DataFrame) -> DataFrame:
    flagged = (
        posts
        .join(automod_removed(comments), "post_id", "left")
        .join(excluded_for(exclusions, "announcement"), "post_id", "left")
        .join(excluded_for(exclusions, "joke_deltas"), "post_id", "left")
    )

    flair_removed = F.coalesce(F.lower(F.col("link_flair_text")).startswith("removed"), F.lit(False))
    removed_by = F.when(flair_removed, "flair").when(F.col("automod_notice"), "automod")
    flagged = flagged.select(
        *[c for c in flagged.columns if c not in ("automod_notice", "announcement", "joke_deltas")],
        removed_by.isNotNull().alias("removed"),
        removed_by.alias("removed_by"),
        F.coalesce(F.col("announcement"), F.lit(False)).alias("announcement"),
        F.coalesce(F.col("joke_deltas"), F.lit(False)).alias("joke_deltas"),
        post_text_udf("title", "selftext").alias("post_text"),
        (clean_body_udf("selftext") == "").alias("title_only"),
        (F.coalesce(F.col("edited"), F.lit("false")) != "false").alias("was_edited"),
        F.when(F.col("year") == 2017, "test").otherwise("train").alias("split"),
    )
    flagged = flagged.withColumn("no_usable_text", count_words_udf("post_text") < 3)
    return with_duplicates(flagged)


def with_duplicates(posts: DataFrame) -> DataFrame:
    candidate = ~F.col("removed") & ~F.col("announcement") & ~F.col("no_usable_text")
    key = F.when(candidate, F.lower(F.regexp_replace("post_text", r"\s+", " ")))
    window = Window.partitionBy(key).orderBy("created_at", "post_id")
    first = F.first("post_id").over(window)
    is_copy = candidate & (F.row_number().over(window) > 1)
    return posts.withColumn("duplicate_of", F.when(is_copy, first))


def announcement_candidates(posts: DataFrame) -> DataFrame:
    signs = F.concat_ws(
        ",",
        F.when(F.col("distinguished") == "moderator", "moderator"),
        F.when(F.col("stickied"), "stickied"),
        F.when(F.col("title").rlike(ANNOUNCEMENT_TITLE), "title"),
    )
    return posts.select("post_id", "created_at", "title", signs.alias("signs")).where(F.col("signs") != "")


def repeat_award_threads(comments: DataFrame) -> DataFrame:
    return (
        comments
        .where("is_award AND award_by_op")
        .groupBy("post_id", F.col("parent_id").alias("receiver_id"))
        .agg(F.count_distinct("comment_id").alias("n_awards"))
        .where(F.col("n_awards") >= 2)
    )


def op_award_threads(comments: DataFrame, min_receivers: int = 10, min_share: float = 0.5) -> DataFrame:
    op_award = F.col("is_award") & F.col("award_by_op")
    others = ~F.col("is_bot") & ~F.col("is_mod") & ~F.col("is_op")
    threads = comments.groupBy("post_id").agg(
        F.count_distinct(F.when(op_award, F.col("parent_id"))).alias("receivers"),
        F.sum(others.cast("int")).alias("others"),
    )
    threads = threads.withColumn("share", F.try_divide(F.col("receivers"), F.col("others")))
    return threads.where((F.col("receivers") >= min_receivers) | (F.col("share") > min_share))
