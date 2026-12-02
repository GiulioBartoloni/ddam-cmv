import csv

from pyspark.sql import functions as F

from cmv.clustering import election_check, random_partition, silhouette, tfidf_kmeans
from cmv.config import data_path, get_spark
from cmv.describe import ctfidf, top_words, word_counts
from cmv.metrics import ari, contingency
from cmv.quality import write_rows

K = 35


def main():
    # Create Spark Context and read required data
    spark = get_spark("u1_baselines")
    posts = spark.read.parquet(data_path("parquet", "u1", "posts")).where(F.col("split") == "train")
    emb = spark.read.parquet(data_path("parquet", "u1", "embeddings")).where(F.col("split") == "train").select("post_id", "features")
    chosen = spark.read.parquet(data_path("parquet", "u1", "post_cluster")).where(F.col("split") == "train").select("post_id", "cluster")
    flags = posts.select("post_id", "year", "election_flair")

    # Prepare what is needed for the baselines
    with open(data_path("u1", "grid.csv")) as f:
        grid = [r for r in csv.DictReader(f) if r["algorithm"] == "bisecting" and int(r["k"]) == K]
    other_run = f"bisecting_k{K}_s{min(grid, key=lambda r: float(r['cost']))['seed']}"
    sizes = {r.cluster: r["count"] for r in chosen.groupBy("cluster").count().collect()}
    tfidf = tfidf_kmeans(posts.select("post_id", "post_text"), K, 1).cache()
    n_train, n_tfidf = posts.count(), tfidf.count()
    print(f"other algorithm: {other_run}")
    print(f"tfidf baseline: {n_train - n_tfidf:,} of {n_train:,} training posts dropped (no vocabulary word)")

    # Score the model and the baselines
    partitions = {
        "chosen": chosen,
        "other_algorithm": spark.read.parquet(data_path("u1", "grid_labels", other_run)),
        "random": random_partition(chosen, sizes, 1),
        "tfidf": tfidf.select("post_id", "cluster"),
    }
    reference = chosen.withColumnRenamed("cluster", "b")
    rows = []
    for name, labels in partitions.items():
        space = tfidf if name == "tfidf" else labels.join(emb, "post_id")
        rows.append({
            "partition": name,
            "silhouette": silhouette(space, "cluster"),
            **election_check(labels.join(flags, "post_id")),
            "ari_vs_chosen": ari(contingency(labels.withColumnRenamed("cluster", "a").join(reference, "post_id"), "a", "b")),
        })
        print(rows[-1], "(silhouette in TF-IDF space)" if name == "tfidf" else "")

    # Write results
    write_rows(data_path("u1", "baselines.csv"), list(rows[0]), [list(r.values()) for r in rows])

    # Describe the TF-IDF baseline
    counts, vocab = word_counts(posts.select("post_id", "post_text"), partitions["tfidf"])
    sizes_tfidf = {r.cluster: r["count"] for r in partitions["tfidf"].groupBy("cluster").count().collect()}
    print("\ntfidf clusters:")
    for c, words in enumerate(top_words(ctfidf(counts), vocab)):
        print(f"{c:2} ({sizes_tfidf.get(c, 0):5,}): {', '.join(words)}")


if __name__ == "__main__":
    main()
