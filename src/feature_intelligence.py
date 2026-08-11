import pandas as pd
import numpy as np


class FeatureIntelligence:
    """Analyzes and classifies dataset columns."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    # ==================================================
    # BASIC COLUMN INFORMATION
    # ==================================================

    def column_info(self, column):
        """Return basic information about a column."""

        series = self.data[column]

        return {
            "name": column,
            "dtype": str(series.dtype),
            "count": int(series.count()),
            "missing": int(series.isnull().sum()),
            "unique": int(series.nunique(dropna=True)),
            "total": len(series)
        }

    # ==================================================
    # MISSING RATIO
    # ==================================================

    def missing_ratio(self, column):
        """Return percentage of missing values."""

        if len(self.data) == 0:
            return 0.0

        return round(
            self.data[column].isnull().mean() * 100,
            2
        )

    # ==================================================
    # UNIQUE RATIO
    # ==================================================

    def unique_ratio(self, column):
        """Return percentage of unique values."""

        if len(self.data) == 0:
            return 0.0

        return round(
            self.data[column].nunique(dropna=True)
            / len(self.data)
            * 100,
            2
        )

    # ==================================================
    # NUMERICAL DETECTION
    # ==================================================

    def is_numeric(self, column):
        """Check whether a column is numerical."""

        return pd.api.types.is_numeric_dtype(
            self.data[column]
        )

    # ==================================================
    # BOOLEAN DETECTION
    # ==================================================

    def is_boolean(self, column):
        """Check whether a column is boolean."""

        return pd.api.types.is_bool_dtype(
            self.data[column]
        )

    # ==================================================
    # DATETIME DETECTION
    # ==================================================

    def is_datetime(self, column):
        """Check whether a column contains datetime values."""

        series = self.data[column]

        # Already a datetime dtype
        if pd.api.types.is_datetime64_any_dtype(series):
            return True

        # Don't try to interpret numerical columns as dates
        if self.is_numeric(column):
            return False

        # Try converting object/string columns
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            converted = pd.to_datetime(
                series,
                errors="coerce"
            )

            if len(series) == 0:
                return False

            valid_ratio = converted.notna().mean()

            return valid_ratio >= 0.8

        return False

    # ==================================================
    # TEXT DETECTION
    # ==================================================

    def is_text(self, column):
        """Detect free-form text columns."""

        series = self.data[column].dropna()

        if series.empty:
            return False

        # Text should be object/string data
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            return False

        string_series = series.astype(str)

        average_length = string_series.str.len().mean()

        # Number of unique values
        unique_ratio = (
            string_series.nunique()
            / len(string_series)
        )

        # Longer text with many unique values
        if average_length >= 20 and unique_ratio >= 0.5:
            return True

        return False

    # ==================================================
    # IDENTIFIER DETECTION
    # ==================================================

    def is_identifier(self, column):
        """
        Detect columns that are likely identifiers.

        We do NOT classify every high-cardinality numerical
        column as an identifier. Column-name signals are
        much stronger evidence.
        """

        column_name = column.lower().strip()

        identifier_keywords = [
            "id",
            "uuid",
            "code",
            "email",
            "phone",
            "roll",
            "registration",
            "student_id",
            "employee_id",
            "customer_id",
            "product_id",
            "user_id",
            "account_id"
        ]

        # Strong column-name signal
        for keyword in identifier_keywords:

            if keyword in column_name:
                return True

        # High uniqueness is only considered a secondary
        # signal for non-numerical columns.
        if not self.is_numeric(column):

            unique_ratio = self.unique_ratio(column)

            if unique_ratio >= 95:
                return True

        return False

    # ==================================================
    # CATEGORICAL DETECTION
    # ==================================================

    def is_categorical(self, column):
        """Detect categorical columns."""

        if self.is_boolean(column):
            return False

        if self.is_datetime(column):
            return False

        if self.is_text(column):
            return False

        if self.is_identifier(column):
            return False

        series = self.data[column]

        unique_count = series.nunique(
            dropna=True
        )

        return unique_count <= 20

    # ==================================================
    # COLUMN CLASSIFICATION
    # ==================================================

    def classify(self, column):
        """Classify a column according to its likely role."""

        # Boolean first
        if self.is_boolean(column):
            return "Boolean"

        # Datetime second
        if self.is_datetime(column):
            return "Datetime"

        # Free-form text before identifier detection
        if self.is_text(column):
            return "Text"

        # Identifier detection
        if self.is_identifier(column):
            return "Identifier"

        # Numerical columns
        if self.is_numeric(column):
            return "Numerical"

        # Categorical columns
        if self.is_categorical(column):
            return "Categorical"

        return "Unknown"

    # ==================================================
    # FEATURE QUALITY SCORE
    # ==================================================

    def feature_quality_score(self, column):
        """Calculate a basic heuristic feature-quality score."""

        score = 100.0

        # Missing-value penalty
        missing = self.missing_ratio(column)

        score -= missing * 0.5

        # Constant column
        if self.data[column].nunique(
            dropna=False
        ) <= 1:
            score -= 40

        # Very high-cardinality categorical feature
        if (
            self.classify(column) == "Categorical"
            and self.unique_ratio(column) > 80
        ):
            score -= 20

        return round(
            max(0.0, min(100.0, score)),
            2
        )

    # ==================================================
    # NUMERICAL DISTRIBUTION
    # ==================================================

    def numerical_distribution(self, column):
        """Analyze the distribution of a numerical column."""

        if not self.is_numeric(column):
            return None

        series = self.data[column].dropna()

        if series.empty:
            return None

        skewness = series.skew()

        if abs(skewness) < 0.5:
            distribution = "Approximately Symmetric"

        elif skewness >= 0.5:
            distribution = "Right Skewed"

        else:
            distribution = "Left Skewed"

        return {
            "Mean": round(float(series.mean()), 4),
            "Median": round(float(series.median()), 4),
            "Std Dev": round(float(series.std()), 4),
            "Skewness": round(float(skewness), 4),
            "Distribution": distribution
        }

    # ==================================================
    # ANALYZE ONE COLUMN
    # ==================================================

    def analyze_column(self, column):
        """Return complete analysis of one column."""

        info = self.column_info(column)

        return {
            "Column": column,
            "Data Type": info["dtype"],
            "Role": self.classify(column),
            "Missing": info["missing"],
            "Missing %": self.missing_ratio(column),
            "Unique Values": info["unique"],
            "Unique %": self.unique_ratio(column),
            "Quality Score": self.feature_quality_score(column)
        }

    # ==================================================
    # ANALYZE ENTIRE DATASET
    # ==================================================

    def analyze(self):
        """Analyze every column in the dataset."""

        results = []

        for column in self.data.columns:

            results.append(
                self.analyze_column(column)
            )

        return pd.DataFrame(results)