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


def test_plain_conf_has_no_sparknlp():
    assert "spark.jars.packages" not in spark_conf({})
    assert "spark.serializer" not in spark_conf({})


def test_sparknlp_conf():
    conf = spark_conf({"CMV_DATA_DIR": "/tmp/d"}, sparknlp=True)
    assert conf["spark.jars.packages"] == "com.johnsnowlabs.nlp:spark-nlp_2.13:7.0.1"
    assert conf["spark.serializer"] == "org.apache.spark.serializer.KryoSerializer"
    assert conf["spark.kryoserializer.buffer.max"] == "2000M"
    assert conf["spark.jars.ivy"] == "/tmp/d/sparknlp/ivy"
    assert conf["spark.jsl.settings.pretrained.cache_folder"] == "/tmp/d/sparknlp/models"
