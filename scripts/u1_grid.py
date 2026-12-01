import os

import matplotlib.pyplot as plt
import numpy as np
from pyspark.sql import functions as F

from cmv.clustering import ALGORITHMS, KS, SEEDS, pick, rank, run_grid, stability
from cmv.config import data_path, get_spark
from cmv.quality import write_rows

RULE_KS = [25, 30, 35, 40] # defined as the best Ks to keep

# Summarise results across seeds
def summarise(results: list[dict], stab: dict) -> dict:
    out = {}
    for algorithm in ALGORITHMS:
        for k in KS:
            runs = [r for r in results if r["algorithm"] == algorithm and r["k"] == k]
            sil = [r["silhouette"] for r in runs]
            out[algorithm, k] = {
                "mean": np.mean(sil), "min": min(sil), "max": max(sil),
                "cost": np.mean([r["cost"] for r in runs]), "stability": stab[algorithm, k],
            }
    return out

# Plot summary graph
def plot(summary: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for algorithm in ALGORITHMS:
        s = [summary[algorithm, k] for k in KS]
        mean = np.array([x["mean"] for x in s])
        err = [mean - [x["min"] for x in s], [x["max"] for x in s] - mean]
        axes[0].errorbar(KS, mean, yerr=err, marker="o", capsize=3, label=algorithm)
        axes[1].plot(KS, [x["cost"] for x in s], marker="o", label=algorithm)
        axes[2].plot(KS, [x["stability"] for x in s], marker="o", label=algorithm)
    for ax, title in zip(axes, ["Silhouette (cosine), min-max over seeds", "Training cost, mean over seeds",
                                "Stability (mean ARI between seeds)"]):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("k")
        ax.axvspan(25, 40, color="0.92", zorder=0)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    # Create Spark Context and read required data
    spark = get_spark("u1_grid")
    emb = spark.read.parquet(data_path("parquet", "u1", "embeddings"))
    # Posts are read, split across train and test and joined with election flair
    flags = spark.read.parquet(data_path("parquet", "u1", "posts")).select("post_id", "election_flair")
    train = emb.where(F.col("split") == "train").join(flags, "post_id").cache()
    print(f"training posts: {train.count():,}")

    # Run the grid
    labels_dir, out = data_path("u1", "grid_labels"), data_path("u1")
    results = run_grid(train, labels_dir, data_path("u1", "grid_models"))
    write_rows(os.path.join(out, "grid.csv"), list(results[0]), [list(r.values()) for r in results])

    # Run stability check across the different seeds
    stab = {(a, k): stability(spark, [os.path.join(labels_dir, f"{a}_k{k}_s{s}") for s in SEEDS])
            for a in ALGORITHMS for k in KS}
    write_rows(os.path.join(out, "stability.csv"), ["algorithm", "k", "stability"], [(a, k, v) for (a, k), v in stab.items()])

    # Print summary table and graph
    summary = summarise(results, stab)
    plot(summary, os.path.join(out, "grid.png"))
    print("\nalgorithm  k   silhouette mean [min, max]   stability   cost")
    for (a, k), s in summary.items():
        print(f"{a:9}  {k:2}  {s['mean']:.4f} [{s['min']:.4f}, {s['max']:.4f}]      {s['stability']:.3f}   {s['cost']:.1f}")

    # Find the best settings across tested runs
    winners = {}
    for algorithm in ALGORITHMS:
        order = rank([(algorithm, k) for k in RULE_KS], summary)
        winners[algorithm] = order[0]
        print(f"\nstep 1, {algorithm}: ranking of k = {[k for _, k in order]}")
    chosen = pick(list(winners.values()), summary)
    seed = min((r for r in results if (r["algorithm"], r["k"]) == chosen), key=lambda r: r["cost"])["seed"]
    print(f"step 2: {chosen[0]} at k = {chosen[1]}; step 3: seed {seed} (lowest cost)")
    print(f"chosen run: {chosen[0]}_k{chosen[1]}_s{seed}")


if __name__ == "__main__":
    main()
