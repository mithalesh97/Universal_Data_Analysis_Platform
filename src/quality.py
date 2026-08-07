import pandas as pd
import numpy as np


class DataQualityAnalyzer:
    """Analyzes the quality of a Pandas DataFrame."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def missing_values(self):
        """Return missing-value count for every column."""

        return self.data.isnull().sum()

    def total_missing_values(self):
        """Return total number of missing values."""

        return int(self.data.isnull().sum().sum())

    def duplicate_rows(self):
        """Return number of duplicate rows."""

        return int(self.data.duplicated().sum())

    def constant_columns(self):
        """Find columns containing only one unique value."""

        constant = []

        for column in self.data.columns:

            if self.data[column].nunique(dropna=False) <= 1:
                constant.append(column)

        return constant

    def numeric_columns(self):
        """Return names of numeric columns."""

        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    def categorical_columns(self):
        """Return names of categorical columns."""

        return self.data.select_dtypes(
            exclude=np.number
        ).columns.tolist()

    def outliers(self):
        """
        Detect potential outliers using the IQR method.
        Returns the number of outliers for each numeric column.
        """

        result = {}

        for column in self.numeric_columns():

            series = self.data[column].dropna()

            if series.empty:
                result[column] = 0
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outliers = series[
                (series < lower_bound) |
                (series > upper_bound)
            ]

            result[column] = len(outliers)

        return result

    def total_outliers(self):
        """Return total number of detected outliers."""

        return sum(self.outliers().values())

    def quality_score(self):
        """Calculate a simple data-quality score from 0 to 100."""

        total_cells = self.data.shape[0] * self.data.shape[1]

        if total_cells == 0:
            return 0

        missing = self.total_missing_values()
        duplicates = self.duplicate_rows()
        outliers = self.total_outliers()

        missing_penalty = (missing / total_cells) * 40

        duplicate_penalty = (
            duplicates / len(self.data)
        ) * 30 if len(self.data) > 0 else 0

        outlier_penalty = (
            outliers / total_cells
        ) * 30

        score = 100 - (
            missing_penalty +
            duplicate_penalty +
            outlier_penalty
        )

        return round(max(0, score), 2)