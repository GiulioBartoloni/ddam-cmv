from cmv.config import data_path, spark_conf


def test_defaults():
    assert spark_conf({}) == {
        "spark.master": "local[*]",
        "spark.driver.memory": "4g",
        "spark.local.dir": "data/spark-tmp",
        "spark.sql.shuffle.partitions": "48",
        "spark.sql.session.timeZone": "UTC",
    }


def test_overrides():
    conf = spark_conf({"CMV_DRIVER_MEMORY": "8g", "CMV_SPARK_MASTER": "local[4]"})
    assert conf["spark.driver.memory"] == "8g"
    assert conf["spark.master"] == "local[4]"


def test_data_path():
    assert data_path("parquet", "flat", env={}) == "data/parquet/flat"
    assert data_path("parquet", env={"CMV_DATA_DIR": "/x"}) == "/x/parquet"
