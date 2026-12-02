import os

from pyspark.sql import functions as F

from cmv.clustering import centres, load_model
from cmv.config import data_path, get_spark
from cmv.describe import YEARS, ctfidf, nearest_posts, shape_profiles, top_words, word_counts


def main():
    # Create Spark Context and read all required data
    spark = get_spark("u1_describe")
    labels = spark.read.parquet(data_path("parquet", "u1", "post_cluster"))
    posts = spark.read.parquet(data_path("parquet", "u1", "posts"))
    emb = spark.read.parquet(data_path("parquet", "u1", "embeddings"))
    # Split train labels and texts
    train_labels = labels.where(F.col("split") == "train").select("post_id", "cluster")
    train_texts = posts.where(F.col("split") == "train").select("post_id", "post_text")

    # Count each vocabulary word per cluster, then keep each cluster's top c-TF-IDF words
    counts, vocab = word_counts(train_texts, train_labels)
    words = top_words(ctfidf(counts), vocab)
    # Find the training posts closest to each centre of the chosen model
    nearest = nearest_posts(emb.where(F.col("split") == "train"), train_labels, centres(load_model("config/u1_model")))
    # Collect only those posts' titles to the driver
    ids = [p for ps in nearest.values() for p in ps]
    titles = {r.post_id: r.title for r in posts.where(F.col("post_id").isin(ids))
              .select("post_id", F.split("post_text", "\n").getItem(0).alias("title")).collect()}
    # Sizes, title-only share and year shares per cluster, with the two warning flags
    profiles = shape_profiles(labels, posts.select("post_id", "year", "title_only"))

    # Create the cluster sheet
    lines = [f"# U1 cluster sheet ({len(profiles)} clusters, vocabulary {len(vocab):,} words)", ""]
    for p in profiles:
        c = p["cluster"]
        flags = [name for name, on in [("TITLE-ONLY", p["flag_title_only"]), ("YEAR", p["flag_year"])] if on]
        years = ", ".join(f"{y} {p[f'year_{y}']:.0%}" for y in YEARS)
        lines += [
            f"## Cluster {c}{'  [' + ', '.join(flags) + ']' if flags else ''}",
            f"- posts: {p['n_train']:,} train, {p['n_test']:,} in 2017; title-only {p['title_only_share']:.0%}; {years}",
            f"- words: {', '.join(words[c])}",
            *[f"- near centre: {titles[pid]}" for pid in nearest[c]],
            "",
        ]
    os.makedirs(data_path("u1"), exist_ok=True)
    with open(data_path("u1", "cluster_sheet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"wrote {len(profiles)} clusters, {sum(p['flag_title_only'] or p['flag_year'] for p in profiles)} flagged")


if __name__ == "__main__":
    main()
