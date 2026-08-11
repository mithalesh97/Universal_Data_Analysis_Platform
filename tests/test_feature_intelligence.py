import pandas as pd

from src.feature_intelligence import FeatureIntelligence


def create_test_data():

    return pd.DataFrame({
        "Student_ID": [1001, 1002, 1003, 1004],
        "Age": [20, 21, 22, 23],
        "Gender": [
            "Male",
            "Female",
            "Male",
            "Female"
        ],
        "Is_Active": [
            True,
            False,
            True,
            True
        ],
        "Description": [
            "Computer science student",
            "Business management student",
            "Computer science student",
            "Information technology student"
        ]
    })


def test_numeric_classification():

    data = create_test_data()

    engine = FeatureIntelligence(data)

    assert engine.classify("Age") == "Numerical"


def test_identifier_classification():

    data = create_test_data()

    engine = FeatureIntelligence(data)

    assert engine.classify("Student_ID") == "Identifier"


def test_categorical_classification():

    data = create_test_data()

    engine = FeatureIntelligence(data)

    assert engine.classify("Gender") == "Categorical"


def test_boolean_classification():

    data = create_test_data()

    engine = FeatureIntelligence(data)

    assert engine.classify("Is_Active") == "Boolean"


def test_text_classification():

    data = create_test_data()

    engine = FeatureIntelligence(data)

    assert engine.classify("Description") == "Text"


def test_missing_ratio():

    data = pd.DataFrame({
        "Age": [20, 21, None, 23]
    })

    engine = FeatureIntelligence(data)

    assert engine.missing_ratio("Age") == 25