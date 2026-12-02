import csv

import numpy as np
from pyspark.ml.feature import CountVectorizer, RegexTokenizer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Summarizer
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

YEARS = [2013, 2014, 2015, 2016]

# Tokenize text and remove stopwords
def tokenize(texts: DataFrame) -> DataFrame:
    tokens = RegexTokenizer(inputCol="post_text", outputCol="tokens", pattern="[a-zA-Z]{3,}", gaps=False).transform(texts)
    return StopWordsRemover(inputCol="tokens", outputCol="words").transform(tokens)

# Count how often each word appears in each cluster
def word_counts(texts: DataFrame, labels: DataFrame, min_df: int = 20) -> tuple[np.ndarray, list[str]]:
    words = tokenize(texts) #tokenize texts
    vectorizer = CountVectorizer(inputCol="words", outputCol="counts", minDF=min_df).fit(words) #collect every word that appears in at least 20 posts
    sums = (vectorizer.transform(words).join(labels, "post_id")
            .groupBy("cluster").agg(Summarizer.sum(F.col("counts")).alias("total")).collect()) #count and add up per cluster
    counts = np.zeros((max(r.cluster for r in sums) + 1, len(vectorizer.vocabulary)))
    for r in sums:
        counts[r.cluster] = r.total.toArray()
    return counts, vectorizer.vocabulary #return a matrix with one cluster per row, cols are the words

# Give every word a weight per cluster
def ctfidf(counts: np.ndarray) -> np.ndarray:
    tf = counts / counts.sum(axis=1, keepdims=True)
    idf = np.log(1 + counts.sum(axis=1).mean() / counts.sum(axis=0))
    return tf * idf

# For each cluster, return the n words with the highest weight
def top_words(weights: np.ndarray, vocab: list[str], n: int = 8) -> list[list[str]]:
    return [[vocab[j] for j in np.argsort(-row)[:n]] for row in weights]

# Find the n training posts closest to each cluster's center
def nearest_posts(emb: DataFrame, labels: DataFrame, c: np.ndarray, n: int = 3) -> dict[int, list[str]]:
    centres = emb.sparkSession.createDataFrame([(i, row.tolist()) for i, row in enumerate(c)], ["cluster", "centre"])
    dot = F.aggregate(F.zip_with(vector_to_array("features"), "centre", lambda a, b: a * b), F.lit(0.0), lambda s, x: s + x)
    rank = F.row_number().over(Window.partitionBy("cluster").orderBy(F.desc("sim")))
    rows = (emb.join(labels, "post_id").join(F.broadcast(centres), "cluster").withColumn("sim", dot)
            .withColumn("rank", rank).where(F.col("rank") <= n).orderBy("cluster", "rank").collect())
    out = {}
    for r in rows:
        out.setdefault(r.cluster, []).append(r.post_id)
    return out


# Build one summary per cluster
def shape_profiles(labels: DataFrame, posts: DataFrame) -> list[dict]:
    df = labels.join(posts, "post_id")
    train = df.where(F.col("split") == "train")
    year_shares = [F.avg((F.col("year") == y).cast("int")).alias(f"year_{y}") for y in YEARS]
    overall = train.agg(*year_shares).first()
    n_test = {r.cluster: r["count"] for r in df.where(F.col("split") == "test").groupBy("cluster").count().collect()}
    rows = train.groupBy("cluster").agg(
        F.count("*").alias("n_train"), F.avg(F.col("title_only").cast("int")).alias("title_only_share"), *year_shares,
    ).orderBy("cluster").collect()
    profiles = []
    for r in rows:
        p = r.asDict()
        p["n_test"] = n_test.get(r.cluster, 0)
        p["flag_title_only"] = p["title_only_share"] > 0.7
        p["flag_year"] = any(p[f"year_{y}"] > 2 * overall[f"year_{y}"] for y in YEARS)
        profiles.append(p)
    return profiles

# Read the hand-made grouping CSV
def read_topics(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return [{**row, "cluster": int(row["cluster"])} for row in csv.DictReader(f)] # csv gives strings: cluster as int

# Check the grouping covers every cluster exactly once, then add the broad topic to every post
def apply_grouping(post_cluster: DataFrame, topics: list[dict]) -> DataFrame:
    mapped = [t["cluster"] for t in topics]
    present = {r.cluster for r in post_cluster.select("cluster").distinct().collect()}
    if len(mapped) != len(set(mapped)):
        raise ValueError("a cluster appears twice in the topics")
    if set(mapped) != present:
        raise ValueError(f"clusters differ: missing {present - set(mapped)}, unknown {set(mapped) - present}")
    if any(not t["broad_topic"].strip() for t in topics):
        raise ValueError("a broad topic is empty")
    mapping = post_cluster.sparkSession.createDataFrame([(t["cluster"], t["broad_topic"]) for t in topics],
                                                        ["cluster", "broad_topic"])
    return post_cluster.join(F.broadcast(mapping), "cluster").select("post_id", "split", "cluster", "broad_topic")
