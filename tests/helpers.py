from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def values(df: DataFrame, key: str, col: str) -> dict:
    return {row[0]: row[1] for row in df.select(key, col).collect()}


def seconds(df: DataFrame, key: str, col: str) -> dict:
    return {row[0]: row[1] for row in df.select(key, F.unix_timestamp(col)).collect()}
