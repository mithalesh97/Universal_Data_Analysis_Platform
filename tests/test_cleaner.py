import pandas as pd

from src.cleaner import DataCleaner


def test_remove_duplicates():

    data = pd.DataFrame({
        "Name": ["Ram", "Sita", "Ram"],
        "Age": [20, 21, 20]
    })

    cleaner = DataCleaner(data)

    removed = cleaner.remove_duplicates()

    assert removed == 1
    assert len(cleaner.get_clean_data()) == 2


def test_median_missing_value():

    data = pd.DataFrame({
        "Age": [20, 21, None, 23]
    })

    cleaner = DataCleaner(data)

    cleaner.handle_missing_values("median")

    result = cleaner.get_clean_data()

    assert result["Age"].isnull().sum() == 0
    assert result["Age"].iloc[2] == 21


def test_constant_column_removal():

    data = pd.DataFrame({
        "Name": ["Ram", "Sita", "Hari"],
        "Country": ["Nepal", "Nepal", "Nepal"]
    })

    cleaner = DataCleaner(data)

    removed = cleaner.remove_constant_columns()

    assert "Country" in removed
    assert "Country" not in cleaner.get_clean_data().columns


def test_reset():

    data = pd.DataFrame({
        "Age": [20, 21, 21]
    })

    cleaner = DataCleaner(data)

    cleaner.remove_duplicates()

    assert len(cleaner.get_clean_data()) == 2

    cleaner.reset()

    assert len(cleaner.get_clean_data()) == 3