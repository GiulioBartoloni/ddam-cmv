import itertools
import os

import numpy as np

from pyspark.ml import PipelineModel
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from cmv.metrics import ari, contingency

ALGORITHMS = {"kmeans": KMeans, "bisecting": BisectingKMeans}
KS = [15, 20, 25, 30, 35, 40, 50]
SEEDS = [1, 2, 3]


def fit(train: DataFrame, algorithm: str, k: int, seed: int):
    return ALGORITHMS[algorithm](k=k, seed=seed, maxIter=50, distanceMeasure="cosine").fit(train)


def save_model(model, path: str) -> None:
    PipelineModel([model]).write().overwrite().save(path)


def load_model(path: str) -> PipelineModel:
    return PipelineModel.load(path)


def assign(emb: DataFrame, model: PipelineModel) -> DataFrame:
    return model.transform(emb).select("post_id", "split", F.col("prediction").alias("cluster"))


def centres(model: PipelineModel) -> np.ndarray:
    c = np.array(model.stages[0].clusterCenters())
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def silhouette(predictions: DataFrame, prediction_col: str = "prediction") -> float:
    return ClusteringEvaluator(predictionCol=prediction_col, distanceMeasure="cosine").evaluate(predictions)


def election_check(labels: DataFrame) -> dict:
    rows = labels.groupBy("cluster").agg(
        F.sum(F.col("election_flair").cast("int")).alias("election"),
        F.sum((F.col("year") == 2016).cast("int")).alias("n_2016"),
    ).collect()
    total_election = sum(r.election for r in rows)
    total_2016 = sum(r.n_2016 for r in rows)
    first, second = sorted(rows, key=lambda r: r.election, reverse=True)[:2]
    top1 = first.election / total_election
    return {
        "top1": top1,
        "top2": (first.election + second.election) / total_election,
        "lift1": top1 / (first.n_2016 / total_2016),
    }


def run_grid(train: DataFrame, labels_dir: str, models_dir: str) -> list[dict]:
    results = []
    for algorithm, k, seed in itertools.product(ALGORITHMS, KS, SEEDS):
        name = f"{algorithm}_k{k}_s{seed}"
        model = fit(train, algorithm, k, seed)
        save_model(model, os.path.join(models_dir, name))
        labels = model.transform(train).withColumnRenamed("prediction", "cluster")
        labels.select("post_id", "cluster").write.mode("overwrite").parquet(os.path.join(labels_dir, name))
        row = {
            "algorithm": algorithm, "k": k, "seed": seed,
            "n_clusters": sum(1 for size in model.summary.clusterSizes if size > 0),
            "silhouette": silhouette(labels, "cluster"),
            "cost": model.summary.trainingCost,
            "n_iter": model.summary.numIter,
            **election_check(labels),
        }
        print(row, flush=True)
        results.append(row)
    return results


def stability(spark: SparkSession, paths: list[str]) -> float:
    scores = []
    for p, q in itertools.combinations(paths, 2):
        a = spark.read.parquet(p).withColumnRenamed("cluster", "a")
        b = spark.read.parquet(q).withColumnRenamed("cluster", "b")
        scores.append(ari(contingency(a.join(b, "post_id"), "a", "b")))
    return sum(scores) / len(scores)
