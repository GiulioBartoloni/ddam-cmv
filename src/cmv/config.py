import os
import sys
from collections.abc import Mapping

from pyspark.sql import SparkSession


def spark_conf(env: Mapping[str, str], sparknlp: bool = False) -> dict[str, str]:
    conf = {
        "spark.master": env.get("CMV_SPARK_MASTER", "local[*]"),
        "spark.driver.memory": env.get("CMV_DRIVER_MEMORY", "4g"),
        "spark.local.dir": env.get("CMV_LOCAL_DIR", "data/spark-tmp"),
        "spark.sql.shuffle.partitions": env.get("CMV_SHUFFLE_PARTITIONS", "48"),
        "spark.sql.session.timeZone": "UTC",
    }
    if sparknlp:
        conf.update({
            "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
            "spark.kryoserializer.buffer.max": "2000M",
            "spark.jars.packages": "com.johnsnowlabs.nlp:spark-nlp_2.13:7.0.1",
            "spark.jars.ivy": os.path.abspath(data_path("sparknlp", "ivy", env=env)),
            "spark.jsl.settings.pretrained.cache_folder": os.path.abspath(data_path("sparknlp", "models", env=env)),
        })
    return conf

# Used for all writes and reads, it builds the file path under the project data folder
def data_path(*parts: str, env: Mapping[str, str] | None = None) -> str:
    if env is None:
        env = os.environ
    return os.path.join(env.get("CMV_DATA_DIR", "data"), *parts)

# Builds the SparkSession every script uses
def get_spark(app_name: str, sparknlp: bool = False) -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    builder = SparkSession.builder.appName(app_name)
    for key, value in spark_conf(os.environ, sparknlp).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
