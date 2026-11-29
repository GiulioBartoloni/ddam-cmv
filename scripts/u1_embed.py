import argparse
import os
import time

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.embed import embed_posts


def embed_and_write(posts: DataFrame, path: str, label: str) -> None:
    n = posts.count()
    start = time.time()
    embed_posts(posts).write.mode("overwrite").parquet(path)
    seconds = time.time() - start
    print(f"{label}: {n:,} posts in {seconds:.0f} s ({1000 * seconds / n:.0f} ms per post)")


def check(emb: DataFrame, expected: int) -> None:
    values = vector_to_array("features")
    norm = F.sqrt(F.aggregate(F.transform(values, lambda x: x * x), F.lit(0.0), lambda acc, x: acc + x))
    bad = emb.where(F.col("features").isNull() | (F.size(values) != 384) | (F.abs(norm - 1) > 1e-3)).count()
    rows = emb.count()
    if rows != expected or bad:
        raise SystemExit(f"check failed: {rows:,} rows instead of {expected:,}, {bad:,} bad vectors")
    print(f"check passed: {rows:,} rows, every vector has 384 values and length 1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    spark = get_spark("u1_embed", sparknlp=True)
    posts = spark.read.parquet(data_path("parquet", "u1", "posts"))
    blank = posts.where(F.coalesce(F.trim("post_text"), F.lit("")) == "").count()
    if blank:
        raise SystemExit(f"{blank} posts have no text")

    if args.limit:
        path = data_path("parquet", "u1", "embeddings_timing")
        embed_and_write(posts.orderBy(F.rand(20261130)).limit(args.limit), path, "timing sample")
        check(spark.read.parquet(path), args.limit)
        return

    for year in range(2013, 2018):
        path = data_path("parquet", "u1", "embeddings", f"year={year}")
        if os.path.exists(os.path.join(path, "_SUCCESS")):
            print(f"{year}: already written, skipped")
            continue
        embed_and_write(posts.where(F.col("year") == year), path, str(year))
    check(spark.read.parquet(data_path("parquet", "u1", "embeddings")), posts.count())


if __name__ == "__main__":
    main()
