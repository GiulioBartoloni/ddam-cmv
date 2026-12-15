import os
import sys
import time

import pytest
from pyspark.sql import SparkSession

from cmv.config import spark_conf

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

# A zone where 23:30 UTC on 31 December is already the next year, so code that uses local time instead of UTC fails.
os.environ["TZ"] = "Europe/Rome"
if hasattr(time, "tzset"):
    time.tzset()


@pytest.fixture(scope="session")
def spark():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    conf = spark_conf({"CMV_SPARK_MASTER": "local[2]", "CMV_SHUFFLE_PARTITIONS": "2", "CMV_DRIVER_MEMORY": "1g"})
    builder = SparkSession.builder.appName("cmv-tests")
    for key, value in conf.items():
        builder = builder.config(key, value)
    session = builder.getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "threads.jsonl")


@pytest.fixture(scope="session")
def lines(spark):
    return spark.read.text(FIXTURE)


@pytest.fixture(scope="session")
def flat_posts(lines):
    from cmv.flatten import parse_posts

    return parse_posts(lines).cache()


@pytest.fixture(scope="session")
def flat_comments(lines):
    from cmv.flatten import parse_comments

    return parse_comments(lines).cache()


@pytest.fixture(scope="session")
def marked(flat_posts, flat_comments):
    from cmv.authors import mark_authors

    posts, comments = mark_authors(flat_posts, flat_comments)
    return posts.cache(), comments.cache()


EXCLUSIONS = os.path.join(os.path.dirname(__file__), "fixtures", "exclusions.csv")


@pytest.fixture(scope="session")
def clean(spark, flat_posts, flat_comments):
    from cmv.clean import build_clean
    from cmv.flags import read_exclusions

    posts, comments = build_clean(flat_posts, flat_comments, read_exclusions(spark, EXCLUSIONS))
    return posts.cache(), comments.cache()
