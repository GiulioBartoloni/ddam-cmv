from pyspark.sql import functions as F

from cmv.config import data_path, get_spark
from cmv.describe import apply_grouping, read_topics
from cmv.quality import write_rows


def main():
    # Create Spark Context and read the hand-made grouping and the post clusters
    spark = get_spark("u1_group")
    topics = read_topics("config/u1_topics.csv")
    post_cluster = spark.read.parquet(data_path("parquet", "u1", "post_cluster"))
    # Check the grouping and add the broad topic to every post
    path = data_path("parquet", "u1", "post_topic")
    apply_grouping(post_cluster, topics).write.mode("overwrite").parquet(path)

    # Read the result back and print posts per broad topic, training and 2017 side by side
    out = spark.read.parquet(path)
    rows = out.groupBy("broad_topic").pivot("split", ["train", "test"]).count().orderBy(F.desc("train")).collect() # pivot: one column per split
    print(f"rows: {out.count():,}, broad topics: {len(rows)}")
    for r in rows:
        print(f"{r.broad_topic:32} train {r.train or 0:6,}  test {r.test or 0:5,}")

    # Save map
    write_rows("config/u1_post_topic.csv", ["post_id", "split", "cluster", "broad_topic"],
               [(r.post_id, r.split, r.cluster, r.broad_topic) for r in out.orderBy("post_id").collect()])
    # Posts per cluster, all years, for the topic map figure
    write_rows(data_path("u1", "cluster_sizes.csv"), ["cluster", "posts"], sorted(out.groupBy("cluster").count().collect()))


if __name__ == "__main__":
    main()
