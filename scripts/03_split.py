import json
import time

from cmv.config import data_path, get_spark
from cmv.datasets import hostility, openness, rule2_events, u1
from cmv.quality import checks, distributions, write_rows


def main():
    spark = get_spark("03_split")
    start = time.time()
    flat_posts = spark.read.parquet(data_path("parquet", "flat", "posts"))
    flat_comments = spark.read.parquet(data_path("parquet", "flat", "comments"))
    posts = spark.read.parquet(data_path("parquet", "clean", "posts"))
    comments = spark.read.parquet(data_path("parquet", "clean", "comments"))
    with open(data_path("quality", "flatten.json")) as f:
        unparsed = json.load(f)["unparsed_lines"]

    outputs = {
        "u1/posts": u1(posts),
        "openness/posts": openness(posts),
        "hostility/posts": hostility(posts),
    }
    outputs["hostility/rule2_events"] = rule2_events(comments, outputs["hostility/posts"])
    for name, df in outputs.items():
        df.coalesce(4).write.mode("overwrite").parquet(data_path("parquet", *name.split("/")))

    written = {name: spark.read.parquet(data_path("parquet", *name.split("/"))) for name in outputs}
    datasets = {name: df for name, df in written.items() if name.endswith("/posts")}
    rows = checks(flat_posts, flat_comments, posts, comments, datasets, unparsed)
    write_rows(data_path("quality", "checks.csv"), ["table", "check", "rows", "flagged", "percent"], rows)
    write_rows(data_path("quality", "distributions.csv"), ["metric", "p50", "p90", "p99", "max"], distributions(posts))

    for table, check, total, flagged, percent in rows:
        print(f"{table:9s} {check:48s} {flagged:>10,} of {total:>10,}  {percent:6.2f}%")
    print("hostility/rule2_events:", written["hostility/rule2_events"].count(), "rows")
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
