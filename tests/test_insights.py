import numpy as np
import pandas as pd

from src.insights import InsightEngine


def test_missing_value_insight():

    data = pd.DataFrame({
        "Age": [20, 21, np.nan, np.nan, np.nan]
    })

    engine = InsightEngine(data)

    insights = engine.missing_value_insights()

    assert len(insights) == 1
    assert insights[0]["column"] == "Age"


def test_constant_column_insight():

    data = pd.DataFrame({
        "Age": [20, 20, 20, 20, 20]
    })

    engine = InsightEngine(data)

    insights = engine.constant_column_insights()

    assert len(insights) == 1
    assert insights[0]["column"] == "Age"


def test_right_skewed_distribution():

    data = pd.DataFrame({
        "Salary": [
            100,
            100,
            100,
            100,
            1000
        ]
    })

    engine = InsightEngine(data)

    insights = engine.distribution_insights()

    assert len(insights) >= 1
    assert "Salary" in insights[0]["column"]


def test_outlier_detection():

    data = pd.DataFrame({
        "Age": [
            20,
            21,
            22,
            23,
            24,
            25,
            100
        ]
    })

    engine = InsightEngine(data)

    insights = engine.outlier_insights()

    assert len(insights) == 1
    assert insights[0]["column"] == "Age"


def test_strong_correlation():

    data = pd.DataFrame({
        "Experience": [1, 2, 3, 4, 5],
        "Salary": [10, 20, 30, 40, 50]
    })

    engine = InsightEngine(data)

    insights = engine.correlation_insights()

    assert len(insights) == 1

    assert (
        "Experience, Salary"
        == insights[0]["column"]
    )


def test_no_correlation_insight():

    data = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [5, 3, 4, 1, 2]
    })

    engine = InsightEngine(data)

    insights = engine.correlation_insights()

    assert len(insights) == 0


def test_identifier_insight():

    data = pd.DataFrame({
        "Student_ID": [1001, 1002, 1003],
        "Age": [20, 21, 22]
    })

    engine = InsightEngine(data)

    insights = engine.identifier_insights()

    assert len(insights) == 1
    assert insights[0]["column"] == "Student_ID"


def test_generate():

    data = pd.DataFrame({
        "Student_ID": [1001, 1002, 1003, 1004, 1005],
        "Age": [20, 21, 22, 23, np.nan],
        "Salary": [10, 20, 30, 40, 50]
    })

    engine = InsightEngine(data)

    insights = engine.generate()

    assert isinstance(insights, list)
    assert len(insights) > 0