from pyspark.sql import DataFrame
from pyspark.sql import functions as F

CONFIRMATION = r"^\s*Confirmed\s*[:\-]"
RULE2 = r"(?i)(rule\s*#?\s*2\b|rude\s+or\s+hostile)"
DELTA_FLAIR = r"(?i)delta|∆|Δ|view\s*changed"


def delta_labels(comments: DataFrame) -> DataFrame:
    comments = comments.withColumn(
        "is_confirmation",
        (F.col("author") == "DeltaBot") & F.coalesce(F.col("body").rlike(CONFIRMATION), F.lit(False)),
    )

    award_ids = comments.where("is_confirmation").select(F.col("parent_id").alias("award_id")).distinct()
    awards = comments.join(award_ids, comments.comment_id == award_ids.award_id).select(
        "award_id",
        F.col("parent_id").alias("receiver_id"),
        F.col("created_at").alias("award_at"),
        F.when(F.col("op_deleted"), None).otherwise(F.col("is_op")).alias("award_by_op"),
    )

    receivers = awards.groupBy("receiver_id").agg(
        F.lit(True).alias("received_delta"),
        F.bool_or("award_by_op").alias("received_op_delta"),
        F.min(F.when(F.col("award_by_op"), F.col("award_at"))).alias("first_op_award_at"),
    )

    labelled = (
        comments
        .join(awards.select("award_id", "award_by_op"), comments.comment_id == awards.award_id, "left")
        .join(receivers, comments.comment_id == receivers.receiver_id, "left")
    )
    not_op_delta = F.when(F.col("op_deleted"), None).otherwise(F.lit(False))
    return labelled.select(
        *comments.columns,
        F.col("award_id").isNotNull().alias("is_award"),
        "award_by_op",
        F.coalesce(F.col("received_delta"), F.lit(False)).alias("received_delta"),
        F.when(F.col("received_delta"), F.col("received_op_delta")).otherwise(not_op_delta).alias("received_op_delta"),
        "first_op_award_at",
    )



def rule2_labels(comments: DataFrame) -> DataFrame:
    is_note = (
        F.col("is_mod")
        & F.lower(F.col("body")).contains("remov")
        & F.col("body").rlike(RULE2)
    )
    comments = comments.withColumn("is_rule2_note", F.coalesce(is_note, F.lit(False)))

    removed = (
        comments
        .where(F.col("is_rule2_note") & F.col("parent_id").startswith("t1_"))
        .groupBy(F.col("parent_id").alias("removed_id"))
        .agg(F.min("created_at").alias("rule2_note_at"))
    )
    labelled = comments.join(removed, comments.comment_id == removed.removed_id, "left")
    return labelled.select(
        *comments.columns,
        F.col("removed_id").isNotNull().alias("rule2_removed"),
        "rule2_note_at",
    )


def unknown_if_op_deleted(value: F.Column) -> F.Column:
    return F.when(F.col("op_deleted"), None).otherwise(value)


def op_award_receivers(comments: DataFrame) -> DataFrame:
    receivers = comments.select(
        F.col("comment_id").alias("parent_id"),
        F.when(F.col("author_deleted"), F.col("comment_id")).otherwise(F.col("author")).alias("receiver"),
    )
    op_awards = comments.where(F.col("is_award") & F.col("award_by_op")).select("post_id", "parent_id")
    return op_awards.join(receivers, "parent_id").groupBy("post_id").agg(F.count_distinct("receiver").alias("awards"))


def post_labels(posts: DataFrame, comments: DataFrame) -> DataFrame:
    real = ~F.col("is_bot") & ~F.col("is_mod")
    per_post = comments.groupBy("post_id").agg(
        F.sum(F.col("is_rule2_note").cast("int")).alias("n_rule2"),
        F.sum(real.cast("int")).alias("n_comments"),
        F.max(real & ~F.col("is_op")).alias("answered"),
    )

    posts = posts.join(per_post, "post_id", "left").join(op_award_receivers(comments), "post_id", "left")
    awards = F.coalesce(F.col("awards"), F.lit(0))
    flair = F.coalesce(F.col("link_flair_text").rlike(DELTA_FLAIR), F.lit(False))
    return posts.select(
        *[c for c in posts.columns if c not in ("awards", "n_rule2", "n_comments", "answered")],
        unknown_if_op_deleted(awards).alias("n_op_awards"),
        unknown_if_op_deleted(awards > 0).alias("op_delta_deltabot"),
        flair.alias("op_delta_flair"),
        unknown_if_op_deleted((awards > 0) | flair).alias("op_delta"),
        F.coalesce(F.col("n_rule2"), F.lit(0)).alias("n_rule2"),
        F.coalesce(F.col("n_comments"), F.lit(0)).alias("n_comments"),
        F.coalesce(F.col("answered"), F.lit(False)).alias("answered"),
    )
