import pandas as pd

from src.visualizer import VisualizationEngine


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


def test_histogram():

    data = create_test_data()

    engine = VisualizationEngine(data)

    fig = engine.histogram("Age")

    assert fig is not None


def test_scatter_plot():

    data = create_test_data()

    engine = VisualizationEngine(data)

    fig = engine.scatter_plot(
        "Age",
        "Salary"
    )

    assert fig is not None


def test_box_plot():

    data = create_test_data()

    engine = VisualizationEngine(data)

    fig = engine.box_plot("Salary")

    assert fig is not None


def test_correlation_heatmap():

    data = create_test_data()

    engine = VisualizationEngine(data)

    fig = engine.correlation_heatmap()

    assert fig is not None