import numpy as np
from pyspark.sql import DataFrame


def contingency(df: DataFrame, a: str, b: str) -> np.ndarray:
    rows = df.groupBy(a, b).count().collect()
    a_labels = sorted({r[0] for r in rows})
    b_labels = sorted({r[1] for r in rows})
    table = np.zeros((len(a_labels), len(b_labels)), dtype=np.int64)
    for r in rows:
        table[a_labels.index(r[0]), b_labels.index(r[1])] = r[2]
    return table


def pairs(x):
    return x * (x - 1) / 2


def ari(table: np.ndarray) -> float:
    index = pairs(table).sum()
    rows = pairs(table.sum(axis=1)).sum()
    cols = pairs(table.sum(axis=0)).sum()
    expected = rows * cols / pairs(table.sum())
    return float((index - expected) / ((rows + cols) / 2 - expected))
