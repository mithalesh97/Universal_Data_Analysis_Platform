import pandas as pd

from src.quality import DataQualityAnalyzer


def test_missing_values():

    data = pd.DataFrame({
        "Age": [20, 21, None],
        "Salary": [30000, 40000, 50000]
    })

    analyzer = DataQualityAnalyzer(data)

    assert analyzer.total_missing_values() == 1


def test_duplicate_rows():

    data = pd.DataFrame({
        "Name": ["Ram", "Sita", "Ram"],
        "Age": [20, 21, 20]
    })

    analyzer = DataQualityAnalyzer(data)

    assert analyzer.duplicate_rows() == 1


def test_constant_columns():

    data = pd.DataFrame({
        "Name": ["Ram", "Sita", "Hari"],
        "Country": ["Nepal", "Nepal", "Nepal"]
    })

    analyzer = DataQualityAnalyzer(data)

    assert "Country" in analyzer.constant_columns()