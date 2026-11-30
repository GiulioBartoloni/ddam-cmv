import argparse
import os
import shutil

from pyspark.sql import functions as F

from cmv.clustering import assign, load_model
from cmv.config import data_path, get_spark

MODEL_DIR = "config/u1_model"


def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-grid")
    args = parser.parse_args()

    # If 'from-grid' is enabled, this is used to keep the model fixed
    if args.from_grid:
        source = data_path("u1", "grid_models", args.from_grid)
        if not os.path.isdir(source):
            raise SystemExit(f"no grid run at {source}")
        shutil.rmtree(MODEL_DIR, ignore_errors=True)
        shutil.copytree(source, MODEL_DIR)

    # Create Spark Context and read data
    spark = get_spark("u1_assign")
    emb = spark.read.parquet(data_path("parquet", "u1", "embeddings"))
    path = data_path("parquet", "u1", "post_cluster")
    # Assign cluster numbers to the embeddings and write the file
    assign(emb, load_model(MODEL_DIR)).write.mode("overwrite").parquet(path)
    # Check file write
    out = spark.read.parquet(path)
    print(f"rows: {out.count():,}, test: {out.where(F.col('split') == 'test').count():,}")
    sizes = out.groupBy("cluster").pivot("split", ["train", "test"]).count().orderBy("cluster").collect()
    for r in sizes:
        print(f"cluster {r.cluster:2}: train {r.train or 0:5,}  test {r.test or 0:5,}")


if __name__ == "__main__":
    main()
