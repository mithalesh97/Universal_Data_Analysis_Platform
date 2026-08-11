import pandas as pd
import numpy as np


class StatisticsEngine:
    """Performs statistical analysis on a DataFrame."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    # --------------------------------------------------
    # COLUMN TYPE DETECTION
    # --------------------------------------------------

    def numeric_columns(self):
        """Return numerical columns."""

        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    def categorical_columns(self):
        """Return categorical/text columns."""

        return self.data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

    def boolean_columns(self):
        """Return boolean columns."""

        return self.data.select_dtypes(
            include=["bool"]
        ).columns.tolist()

    def datetime_columns(self):
        """Return datetime columns."""

        return self.data.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

    # --------------------------------------------------
    # DESCRIPTIVE STATISTICS
    # --------------------------------------------------

    def descriptive_statistics(self):
        """
        Calculate descriptive statistics
        for numerical columns.
        """

        numeric = self.data[
            self.numeric_columns()
        ]

        if numeric.empty:
            return pd.DataFrame()

        result = pd.DataFrame(index=numeric.columns)

        result["Count"] = numeric.count()
        result["Mean"] = numeric.mean()
        result["Median"] = numeric.median()
        result["Min"] = numeric.min()
        result["Max"] = numeric.max()

        result["Range"] = (
            numeric.max() - numeric.min()
        )

        result["Variance"] = numeric.var()
        result["Std Dev"] = numeric.std()

        result["Q1"] = numeric.quantile(0.25)
        result["Q2"] = numeric.quantile(0.50)
        result["Q3"] = numeric.quantile(0.75)

        result["IQR"] = (
            result["Q3"] - result["Q1"]
        )

        result["Skewness"] = numeric.skew()
        result["Kurtosis"] = numeric.kurtosis()

        return result.round(4)

    # --------------------------------------------------
    # MODE
    # --------------------------------------------------

    def mode(self):
        """Return mode of each column."""

        result = {}

        for column in self.data.columns:

            modes = self.data[column].mode()

            if not modes.empty:
                result[column] = modes.iloc[0]

            else:
                result[column] = np.nan

        return pd.Series(result)

    # --------------------------------------------------
    # COVARIANCE
    # --------------------------------------------------

    def covariance_matrix(self):
        """Return covariance matrix."""

        numeric = self.data[
            self.numeric_columns()
        ]

        if numeric.empty:
            return pd.DataFrame()

        return numeric.cov().round(4)

    # --------------------------------------------------
    # CORRELATION
    # --------------------------------------------------

    def correlation_matrix(self):
        """Return Pearson correlation matrix."""

        numeric = self.data[
            self.numeric_columns()
        ]

        if numeric.empty:
            return pd.DataFrame()

        return numeric.corr().round(4)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    def summary(self):
        """Return a complete statistical summary."""

        return {
            "numeric_columns": self.numeric_columns(),
            "categorical_columns": self.categorical_columns(),
            "boolean_columns": self.boolean_columns(),
            "datetime_columns": self.datetime_columns(),
            "descriptive_statistics":
                self.descriptive_statistics(),
            "mode":
                self.mode(),
            "covariance":
                self.covariance_matrix(),
            "correlation":
                self.correlation_matrix()
        }