import itertools
import os

import numpy as np

from pyspark.ml import PipelineModel
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import IDF, CountVectorizer, Normalizer
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from cmv.describe import tokenize
from cmv.metrics import ari, contingency

ALGORITHMS = {"kmeans": KMeans, "bisecting": BisectingKMeans}
KS = [15, 20, 25, 30, 35, 40, 50]
SEEDS = [1, 2, 3]

# Train a clustering model for one grid setting and return the trained model
def fit(train: DataFrame, algorithm: str, k: int, seed: int):
    return ALGORITHMS[algorithm](k=k, seed=seed, maxIter=50, distanceMeasure="cosine").fit(train)

# Save a pretrained clustering model to disk
def save_model(model, path: str) -> None:
    PipelineModel([model]).write().overwrite().save(path)

# Load a model from disk path
def load_model(path: str) -> PipelineModel:
    return PipelineModel.load(path)

# Assign cluster number to the embeddings
def assign(emb: DataFrame, model: PipelineModel) -> DataFrame:
    return model.transform(emb).select("post_id", "split", F.col("prediction").alias("cluster"))

# Get cluster centers from a given model
def centres(model: PipelineModel) -> np.ndarray:
    c = np.array(model.stages[0].clusterCenters())
    return c / np.linalg.norm(c, axis=1, keepdims=True)

# Scores how well separated clusters are (-1,1)
def silhouette(predictions: DataFrame, prediction_col: str = "prediction") -> float:
    return ClusteringEvaluator(predictionCol=prediction_col, distanceMeasure="cosine").evaluate(predictions)

# We check if the clustering gather the 2016 US election (flaired by moderators) posts into one or more clusters
def election_check(labels: DataFrame) -> dict:
    # Per cluster: count election posts and 2016 posts
    rows = labels.groupBy("cluster").agg(
        F.sum(F.col("election_flair").cast("int")).alias("election"),
        F.sum((F.col("year") == 2016).cast("int")).alias("n_2016"),
    ).collect()
    total_election = sum(r.election for r in rows)
    total_2016 = sum(r.n_2016 for r in rows)
    first, second = sorted(rows, key=lambda r: (r.election, r.n_2016), reverse=True)[:2] # the two clusters with most election posts
    top1 = first.election / total_election # share of election posts in the top cluster
    return {
        "top1": top1,
        "top2": (first.election + second.election) / total_election, # share in the top two clusters
        "lift1": top1 / (first.n_2016 / total_2016), # top1 over that cluster's share of 2016 posts
    }

# Run all trainings
def run_grid(train: DataFrame, labels_dir: str, models_dir: str) -> list[dict]:
    results = []
    # Run the whole grid (n_algorighms(2) * n_k(7) * n_seeds(3))
    for algorithm, k, seed in itertools.product(ALGORITHMS, KS, SEEDS):
        name = f"{algorithm}_k{k}_s{seed}"
        # Train and save the model with selected params
        model = fit(train, algorithm, k, seed)
        save_model(model, os.path.join(models_dir, name))
        # Extract labels and append to result array
        labels = model.transform(train).withColumnRenamed("prediction", "cluster")
        labels.select("post_id", "cluster").write.mode("overwrite").parquet(os.path.join(labels_dir, name))
        row = {
            "algorithm": algorithm, "k": k, "seed": seed,
            "n_clusters": sum(1 for size in model.summary.clusterSizes if size > 0),
            "silhouette": silhouette(labels, "cluster"),
            "cost": model.summary.trainingCost,
            "n_iter": model.summary.numIter if algorithm == "kmeans" else None,
            **election_check(labels),
        }
        print(row, flush=True)
        results.append(row)
    return results

# How much the seeds of one setting agree: mean ARI over every pair of their saved labels
def stability(spark: SparkSession, paths: list[str]) -> float:
    scores = []
    for p, q in itertools.combinations(paths, 2):
        a = spark.read.parquet(p).withColumnRenamed("cluster", "a")
        b = spark.read.parquet(q).withColumnRenamed("cluster", "b")
        scores.append(ari(contingency(a.join(b, "post_id"), "a", "b")))
    return sum(scores) / len(scores)


# Choose one winner from a list of candidates
def pick(candidates: list, summary: dict):
    best = max(candidates, key=lambda c: summary[c]["mean"]) # find highest mean silhouette
    tied = [c for c in candidates
            if summary[best]["mean"] - summary[c]["mean"]
            <= max(summary[best]["max"] - summary[best]["min"], summary[c]["max"] - summary[c]["min"])] # find eventual ties based on seed spread
    return min(tied, key=lambda c: (-summary[c]["stability"], c[1], c[0] != "kmeans")) # break the tie, most stable first, then smaller k, then k-means over bisecting

# Return ordered list based on performance defined in `pick()`
def rank(candidates: list, summary: dict) -> list:
    left, order = list(candidates), []
    while left:
        order.append(pick(left, summary))
        left.remove(order[-1])
    return order


# Random baseline, shuffle the posts and cut them into clusters with exactly the given sizes
def random_partition(df: DataFrame, sizes: dict[int, int], seed: int) -> DataFrame:
    numbered = df.select("post_id").withColumn("i", F.row_number().over(Window.orderBy(F.rand(seed)))) # number posts in random order
    cluster = None
    end = 0
    for c in sorted(sizes):
        end += sizes[c]
        if cluster is None:
            cluster = F.when(F.col("i") <= end, c)
        else:
            cluster = cluster.when(F.col("i") <= end, c)
    return numbered.select("post_id", cluster.alias("cluster"))

# TF-IDF baseline, K-means on word vectors instead of embeddings
def tfidf_kmeans(train_text: DataFrame, k: int, seed: int, min_df: int = 20) -> DataFrame:
    words = tokenize(train_text)
    vectorizer = CountVectorizer(inputCol="words", outputCol="counts", minDF=min_df).fit(words)
    vocab = train_text.sparkSession.createDataFrame([(w,) for w in vectorizer.vocabulary], ["word"])
    # Keep only posts with at least one vocabulary word
    with_vocab_word = words.select("post_id", F.explode("words").alias("word")).join(F.broadcast(vocab), "word", "left_semi")
    counts = vectorizer.transform(words.join(with_vocab_word, "post_id", "left_semi"))
    tfidf = IDF(inputCol="counts", outputCol="tfidf").fit(counts).transform(counts)
    features = Normalizer(inputCol="tfidf", outputCol="features").transform(tfidf)
    model = KMeans(k=k, seed=seed, maxIter=50, distanceMeasure="cosine").fit(features)
    return model.transform(features).select("post_id", F.col("prediction").alias("cluster"), "features")
