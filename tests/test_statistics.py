import numpy as np
import pandas as pd

from src.statistics import StatisticsEngine


def create_test_data():

    return pd.DataFrame({
        "Age": [20, 21, 22, 23, 24],
        "Salary": [30000, 32000, 35000, 37000, 40000],
        "Department": [
            "IT",
            "IT",
            "HR",
            "HR",
            "IT"
        ]
    })


def test_numeric_columns():
    data = create_test_data()

    engine = StatisticsEngine(data)

    assert "Age" in engine.numeric_columns()
    assert "Salary" in engine.numeric_columns()


def test_categorical_columns():
    data = create_test_data()

    engine = StatisticsEngine(data)

    assert "Department" in engine.categorical_columns()


def test_mean():
    data = create_test_data()

    engine = StatisticsEngine(data)

    stats = engine.descriptive_statistics()

    value = stats.loc["Age", "Mean"]

    assert value == 22


def test_median():
    data = create_test_data()

    engine = StatisticsEngine(data)

    stats = engine.descriptive_statistics()

    value = stats.loc["Age", "Median"]

    assert value == 22


def test_correlation_matrix():
    data = create_test_data()

    engine = StatisticsEngine(data)

    correlation = engine.correlation_matrix()

    value = correlation.loc["Age", "Salary"]

    assert isinstance(value, (int, float, np.number))
    assert value > 0