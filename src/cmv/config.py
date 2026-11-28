import os
import sys
from collections.abc import Mapping

from pyspark.sql import SparkSession


def spark_conf(env: Mapping[str, str]) -> dict[str, str]:
    return {
        "spark.master": env.get("CMV_SPARK_MASTER", "local[*]"),
        "spark.driver.memory": env.get("CMV_DRIVER_MEMORY", "4g"),
        "spark.local.dir": env.get("CMV_LOCAL_DIR", "data/spark-tmp"),
        "spark.sql.shuffle.partitions": env.get("CMV_SHUFFLE_PARTITIONS", "48"),
        "spark.sql.session.timeZone": "UTC",
    }


def data_path(*parts: str, env: Mapping[str, str] | None = None) -> str:
    if env is None:
        env = os.environ
    return os.path.join(env.get("CMV_DATA_DIR", "data"), *parts)



def get_spark(app_name: str) -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    builder = SparkSession.builder.appName(app_name)
    for key, value in spark_conf(os.environ).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
