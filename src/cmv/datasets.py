from pyspark.sql import DataFrame
from pyspark.sql import functions as F


# use created flags to exclude removed posts, announcements, duplicates and those with no usable text
def excluded_everywhere() -> F.Column:
    return F.col("removed") | F.col("announcement") | F.col("duplicate_of").isNotNull() | F.col("no_usable_text")


# Select posts needed for the unsupervised task
def u1(posts: DataFrame) -> DataFrame:
    election = F.coalesce(F.lower(F.col("link_flair_text")).contains("election"), F.lit(False))
    return posts.where(~excluded_everywhere()).select(
        "post_id", "created_at", "year", "split", "title_only", election.alias("election_flair"), "post_text",
    )


def openness(posts: DataFrame) -> DataFrame:
    keep = ~excluded_everywhere() & ~F.col("op_deleted") & F.col("answered") & ~F.col("joke_deltas")
    return posts.where(keep).select(
        "post_id", "created_at", "year", "split", "op_delta", "op_delta_deltabot", "op_delta_flair",
        "n_comments", "title_only", "was_edited",
    )


def hostility(posts: DataFrame) -> DataFrame:
    return posts.where(~excluded_everywhere()).select(
        "post_id", "created_at", "year", "split", "n_comments", "n_rule2", "op_deleted",
    )


def rule2_events(comments: DataFrame, hostility_posts: DataFrame) -> DataFrame:
    notes = comments.where("is_rule2_note").select(
        F.col("comment_id").alias("note_id"),
        "post_id",
        F.when(F.col("parent_id").startswith("t1_"), F.col("parent_id")).alias("removed_comment_id"),
        F.col("created_at").alias("note_at"),
    )
    notes = notes.join(hostility_posts.select("post_id"), "post_id")
    removed = comments.select(
        F.col("comment_id").alias("removed_comment_id"),
        F.col("created_at").alias("removed_created_at"),
        F.col("author").alias("removed_author"),
    )
    return notes.join(removed, "removed_comment_id", "left").select(
        "note_id", "post_id", "removed_comment_id", "note_at", "removed_created_at", "removed_author",
    )
