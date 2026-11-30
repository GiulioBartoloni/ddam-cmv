import numpy as np
import pytest

from cmv.clustering import election_check
from cmv.metrics import ari, contingency


def test_ari_identical():
    assert ari(np.array([[3, 0], [0, 2]])) == pytest.approx(1.0)


def test_ari_hand_computed():
    assert ari(np.array([[2, 0, 0], [0, 1, 1]])) == pytest.approx(4 / 7)


def test_contingency_from_spark(spark):
    df = spark.createDataFrame([(5, 0), (5, 0), (9, 1), (9, 2)], ["a", "b"])
    assert (contingency(df, "a", "b") == np.array([[2, 0, 0], [0, 1, 1]])).all()


def test_election_check(spark):
    rows = ([(3, True, 2016)] * 6 + [(3, False, 2016)] * 14 + [(5, True, 2016)] * 2 + [(5, False, 2016)] * 38
            + [(7, True, 2016)] * 2 + [(7, False, 2016)] * 38 + [(0, False, 2015)] * 50)
    got = election_check(spark.createDataFrame(rows, ["cluster", "election_flair", "year"]))
    assert got["top1"] == pytest.approx(0.6) and got["top2"] == pytest.approx(0.8)
    assert got["lift1"] == pytest.approx(0.6 / (20 / 100))


@pytest.mark.parametrize("small_first", [False, True])
def test_election_check_tie_goes_to_lower_lift(spark, small_first):
    big = [(3, True, 2016)] * 5 + [(3, False, 2016)] * 85
    small = [(5, True, 2016)] * 5 + [(5, False, 2016)] * 5
    rows = small + big if small_first else big + small
    got = election_check(spark.createDataFrame(rows, ["cluster", "election_flair", "year"]))
    assert got["lift1"] == pytest.approx(0.5 / (90 / 100))
