import pandas as pd

from src.recommendations import RecommendationEngine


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

    engine = RecommendationEngine(data)

    numeric = engine.numeric_columns()

    assert "Age" in numeric
    assert "Salary" in numeric


def test_categorical_columns():

    data = create_test_data()

    engine = RecommendationEngine(data)

    categorical = engine.categorical_columns()

    assert "Department" in categorical


def test_visualization_recommendations():

    data = create_test_data()

    engine = RecommendationEngine(data)

    recommendations = (
        engine.visualization_recommendations()
    )

    assert len(recommendations) > 0


def test_statistical_recommendations():

    data = create_test_data()

    engine = RecommendationEngine(data)

    recommendations = (
        engine.statistical_recommendations()
    )

    assert len(recommendations) > 0


def test_missing_value_recommendation():

    data = pd.DataFrame({
        "Age": [20, 21, None, 23, None],
        "Salary": [30000, 32000, 35000, 37000, 40000]
    })

    engine = RecommendationEngine(data)

    recommendations = (
        engine.missing_value_recommendations()
    )

    assert len(recommendations) > 0


def test_duplicate_recommendation():

    data = pd.DataFrame({
        "Age": [20, 21, 21, 23],
        "Salary": [30000, 32000, 32000, 37000]
    })

    engine = RecommendationEngine(data)

    recommendations = (
        engine.duplicate_recommendations()
    )

    assert len(recommendations) == 1


def test_constant_column_recommendation():

    data = pd.DataFrame({
        "Age": [20, 21, 22, 23],
        "Constant": [1, 1, 1, 1]
    })

    engine = RecommendationEngine(data)

    recommendations = (
        engine.constant_column_recommendations()
    )

    assert len(recommendations) == 1


def test_empty_dataset():

    data = pd.DataFrame()

    engine = RecommendationEngine(data)

    recommendations = (
        engine.recommend()
    )

    assert len(recommendations) == 1
    assert recommendations[0]["priority"] == "critical"


def test_generate_all_recommendations():

    data = create_test_data()

    engine = RecommendationEngine(data)

    recommendations = engine.recommend()

    assert isinstance(recommendations, list)
    assert len(recommendations) > 0