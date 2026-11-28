from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cmv.authors import mark_authors, null_deleted_authors
from cmv.flags import post_flags
from cmv.labels import delta_labels, post_labels, rule2_labels

POST_COLUMNS = [
    "post_id", "author", "created_at", "year", "split", "post_text", "title_only", "link_flair_text",
    "was_edited", "op_deleted", "n_comments", "answered", "n_op_awards", "op_delta_deltabot",
    "op_delta_flair", "op_delta", "n_rule2", "removed", "removed_by", "announcement", "joke_deltas",
    "no_usable_text", "duplicate_of",
]

COMMENT_COLUMNS = [
    "comment_id", "post_id", "parent_id", "depth", "author", "created_at", "year", "body", "body_state",
    "is_op", "is_bot", "is_mod", "author_deleted", "is_confirmation", "is_award", "award_by_op",
    "received_delta", "received_op_delta", "first_op_award_at", "is_rule2_note", "rule2_removed",
    "rule2_note_at",
]


def with_body_state(comments: DataFrame) -> DataFrame:
    body = F.trim(F.col("body"))
    state = (
        F.when(F.col("body").isNull() | (body == ""), "empty")
        .when(body == "[deleted]", "deleted")
        .when(body == "[removed]", "removed")
        .otherwise("text")
    )
    comments = comments.withColumn("body_state", state)
    return comments.withColumn("body", F.when(F.col("body_state") == "text", F.col("body")))


def build_clean(
    flat_posts: DataFrame, flat_comments: DataFrame, exclusions: DataFrame
) -> tuple[DataFrame, DataFrame]:
    posts, comments = mark_authors(flat_posts, flat_comments)
    comments = rule2_labels(delta_labels(comments))
    posts = post_flags(post_labels(posts, comments), comments, exclusions)
    comments = with_body_state(comments)
    posts = null_deleted_authors(posts).select(*POST_COLUMNS)
    comments = null_deleted_authors(comments).select(*COMMENT_COLUMNS)
    return posts, comments
