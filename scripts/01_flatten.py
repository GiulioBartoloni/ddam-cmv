import json
import os
import time

from cmv.config import data_path, get_spark
from cmv.flatten import count_unparsed, parse_comments, parse_posts


def write_by_year(df, path):
    df.repartition("year").write.mode("overwrite").partitionBy("year").parquet(path)


def main():
    spark = get_spark("01_flatten")
    start = time.time()
    lines = spark.read.text(data_path("raw", "threads.jsonl.bz2"))

    write_by_year(parse_posts(lines), data_path("parquet", "flat", "posts"))
    write_by_year(parse_comments(lines), data_path("parquet", "flat", "comments"))

    counts = {
        "posts": spark.read.parquet(data_path("parquet", "flat", "posts")).count(),
        "comments": spark.read.parquet(data_path("parquet", "flat", "comments")).count(),
        "unparsed_lines": count_unparsed(lines),
    }
    os.makedirs(data_path("quality"), exist_ok=True)
    with open(data_path("quality", "flatten.json"), "w") as f:
        json.dump(counts, f, indent=1)
    print(counts, f"in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
