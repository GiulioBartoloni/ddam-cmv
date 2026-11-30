import argparse
import os
import time

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.embed import embed_posts

# Embed posts
def embed_and_write(posts: DataFrame, path: str, label: str) -> None:
    n = posts.count()
    start = time.time()
    embed_posts(posts).write.mode("overwrite").parquet(path)
    seconds = time.time() - start
    print(f"{label}: {n:,} posts in {seconds:.0f} s ({1000 * seconds / n:.0f} ms per post)")

# Check if the embedding pipeline worked correctly
def check(emb: DataFrame, expected: int) -> None:
    values = vector_to_array("features")
    # Check if normalized, correct length and not null
    norm = F.sqrt(F.aggregate(F.transform(values, lambda x: x * x), F.lit(0.0), lambda acc, x: acc + x))
    bad = emb.where(F.col("features").isNull() | (F.size(values) != 384) | (F.abs(norm - 1) > 1e-3)).count()
    rows = emb.count()
    # Raise error if any check fails
    if rows != expected or bad:
        raise SystemExit(f"check failed: {rows:,} rows instead of {expected:,}, {bad:,} bad vectors")
    print(f"check passed: {rows:,} rows, every vector has 384 values and length 1")


def main():
    # Parse CLI arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    # Create spark context and read posts for the unsupervised task
    spark = get_spark("u1_embed", sparknlp=True)
    posts = spark.read.parquet(data_path("parquet", "u1", "posts"))
    blank = posts.where(F.coalesce(F.regexp_replace("post_text", r"\s", ""), F.lit("")) == "").count()
    if blank:
        raise SystemExit(f"{blank} posts have no text")

    # If a limit of posts to process is set, only those are processed
    if args.limit:
        path = data_path("parquet", "u1", "embeddings_timing")
        embed_and_write(posts.orderBy(F.rand(20261130)).limit(args.limit), path, "timing sample") # Shuffle and embed random N posts
        check(spark.read.parquet(path), args.limit)
        return
    
    # If a limit is not set, process year by year
    for year in range(2013, 2018):
        path = data_path("parquet", "u1", "embeddings", f"year={year}")
        if os.path.exists(os.path.join(path, "_SUCCESS")):
            print(f"{year}: already written, skipped")
            continue
        embed_and_write(posts.where(F.col("year") == year), path, str(year))
    emb = spark.read.parquet(data_path("parquet", "u1", "embeddings"))
    stale = posts.join(emb, "post_id", "left_anti").count() + emb.join(posts, "post_id", "left_anti").count()
    if stale:
        raise SystemExit(f"{stale:,} posts differ between u1/posts and the embeddings: delete data/parquet/u1/embeddings and rerun")
    check(emb, posts.count())


if __name__ == "__main__":
    main()
