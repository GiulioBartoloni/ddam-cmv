from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.describe import apply_grouping, read_topics


def main():
    spark = get_spark("u1_group")
    topics = read_topics("config/u1_topics.csv")
    post_cluster = spark.read.parquet(data_path("parquet", "u1", "post_cluster"))
    path = data_path("parquet", "u1", "post_topic")
    apply_grouping(post_cluster, topics).write.mode("overwrite").parquet(path)

    out = spark.read.parquet(path)
    rows = out.groupBy("broad_topic").pivot("split", ["train", "test"]).count().orderBy(F.desc("train")).collect()
    print(f"rows: {out.count():,}, broad topics: {len(rows)}")
    for r in rows:
        print(f"{r.broad_topic:32} train {r.train or 0:6,}  test {r.test or 0:5,}")


if __name__ == "__main__":
    main()
