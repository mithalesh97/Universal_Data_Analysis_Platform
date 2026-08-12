import pandas as pd
import numpy as np


class InsightEngine:
    """Generates human-readable insights from a dataset."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    # ==================================================
    # MISSING VALUE INSIGHTS
    # ==================================================

    def missing_value_insights(self):
        """Find columns with significant missing values."""

        insights = []

        if self.data.empty:
            return insights

        for column in self.data.columns:

            missing_percentage = (
                self.data[column].isna().mean() * 100
            )

            missing_percentage = float(
                np.asarray(missing_percentage)
            )

            if missing_percentage >= 50:

                insights.append({
                    "type": "warning",
                    "category": "Missing Values",
                    "column": column,
                    "title": f"{column} has severe missing data",
                    "message": (
                        f"{column} contains "
                        f"{missing_percentage:.1f}% missing values."
                    )
                })

            elif missing_percentage >= 20:

                insights.append({
                    "type": "warning",
                    "category": "Missing Values",
                    "column": column,
                    "title": f"{column} has significant missing data",
                    "message": (
                        f"{column} contains "
                        f"{missing_percentage:.1f}% missing values."
                    )
                })

        return insights

    # ==================================================
    # CONSTANT COLUMN INSIGHTS
    # ==================================================

    def constant_column_insights(self):
        """Find columns containing only one unique value."""

        insights = []

        for column in self.data.columns:

            unique_values = self.data[column].nunique(
                dropna=False
            )

            if unique_values <= 1:

                insights.append({
                    "type": "warning",
                    "category": "Feature Quality",
                    "column": column,
                    "title": f"{column} is a constant column",
                    "message": (
                        f"{column} contains only one unique value "
                        "and provides no useful variation."
                    )
                })

        return insights

    # ==================================================
    # NUMERICAL DISTRIBUTION INSIGHTS
    # ==================================================

    def distribution_insights(self):
        """Detect skewness in numerical columns."""

        insights = []

        numeric_columns = self.data.select_dtypes(
            include=np.number
        ).columns

        for column in numeric_columns:

            series = self.data[column].dropna()

            if len(series) < 3:
                continue

            skewness = series.skew()

            if pd.isna(skewness):
                continue

            skewness_value = float(
                np.asarray(skewness)
            )

            if skewness_value >= 1:

                insights.append({
                    "type": "info",
                    "category": "Distribution",
                    "column": column,
                    "title": f"{column} is strongly right-skewed",
                    "message": (
                        f"{column} has a skewness of "
                        f"{skewness_value:.2f}. "
                        "High-value observations may be pulling "
                        "the distribution to the right."
                    )
                })

            elif skewness_value <= -1:

                insights.append({
                    "type": "info",
                    "category": "Distribution",
                    "column": column,
                    "title": f"{column} is strongly left-skewed",
                    "message": (
                        f"{column} has a skewness of "
                        f"{skewness_value:.2f}. "
                        "Low-value observations may be pulling "
                        "the distribution to the left."
                    )
                })

        return insights

    # ==================================================
    # OUTLIER INSIGHTS
    # ==================================================

    def outlier_insights(self):
        """Detect potential outliers using the IQR method."""

        insights = []

        numeric_columns = self.data.select_dtypes(
            include=np.number
        ).columns

        for column in numeric_columns:

            series = self.data[column].dropna()

            if len(series) < 4:
                continue

            # First quartile
            q1 = series.quantile(0.25)

            # Third quartile
            q3 = series.quantile(0.75)

            # Convert pandas Scalar values into Python floats
            q1_value = float(
                np.asarray(q1)
            )

            q3_value = float(
                np.asarray(q3)
            )

            # Interquartile Range
            iqr = q3_value - q1_value

            if iqr == 0:
                continue

            # IQR boundaries
            lower_bound = q1_value - (1.5 * iqr)
            upper_bound = q3_value + (1.5 * iqr)

            # Find outliers
            outliers = series[
                (series < lower_bound)
                | (series > upper_bound)
            ]

            outlier_percentage = (
                len(outliers)
                / len(series)
                * 100
            )

            if outlier_percentage >= 5:

                insights.append({
                    "type": "warning",
                    "category": "Outliers",
                    "column": column,
                    "title": f"{column} contains potential outliers",
                    "message": (
                        f"Approximately "
                        f"{outlier_percentage:.1f}% of values "
                        "fall outside the 1.5×IQR bounds."
                    )
                })

        return insights

    # ==================================================
    # CORRELATION INSIGHTS
    # ==================================================

    def correlation_insights(self):
        """Find strong relationships between numerical variables."""

        insights = []

        numeric = self.data.select_dtypes(
            include=np.number
        )

        if numeric.shape[1] < 2:
            return insights

        correlation = numeric.corr()

        # Convert correlation matrix to a NumPy float array.
        correlation_values = correlation.to_numpy(
            dtype=float
        )

        columns = list(correlation.columns)

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                column_a = str(columns[i])
                column_b = str(columns[j])

                value = correlation_values[i, j]

                if np.isnan(value):
                    continue

                # ==========================================
                # VERY STRONG CORRELATION
                # ==========================================

                if abs(value) >= 0.9:

                    if value > 0:
                        relationship = "very strong positive"
                    else:
                        relationship = "very strong negative"

                    insights.append({
                        "type": "important",
                        "category": "Correlation",
                        "column": f"{column_a}, {column_b}",
                        "title": (
                            f"Very strong relationship: "
                            f"{column_a} and {column_b}"
                        ),
                        "message": (
                            f"{column_a} and {column_b} have a "
                            f"{relationship} linear relationship "
                            f"(r = {value:.2f})."
                        )
                    })

                # ==========================================
                # STRONG CORRELATION
                # ==========================================

                elif abs(value) > 0.8:

                    if value > 0:
                        relationship = "strong positive"
                    else:
                        relationship = "strong negative"

                    insights.append({
                        "type": "info",
                        "category": "Correlation",
                        "column": f"{column_a}, {column_b}",
                        "title": (
                            f"Strong relationship: "
                            f"{column_a} and {column_b}"
                        ),
                        "message": (
                            f"{column_a} and {column_b} have a "
                            f"{relationship} linear relationship "
                            f"(r = {value:.2f})."
                        )
                    })

        return insights

        # Convert the complete correlation matrix
        # to a NumPy float array.
        correlation_values = correlation.to_numpy(
            dtype=float
        )

        columns = list(correlation.columns)

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                column_a = str(columns[i])
                column_b = str(columns[j])

                value = correlation_values[i, j]

                if np.isnan(value):
                    continue

                # Very strong correlation
                if abs(value) >= 0.9:

                    if value > 0:
                        relationship = (
                            "very strong positive"
                        )
                    else:
                        relationship = (
                            "very strong negative"
                        )

                    insights.append({
                        "type": "important",
                        "category": "Correlation",
                        "column": (
                            f"{column_a}, {column_b}"
                        ),
                        "title": (
                            f"Very strong relationship: "
                            f"{column_a} and {column_b}"
                        ),
                        "message": (
                            f"{column_a} and {column_b} have a "
                            f"{relationship} linear relationship "
                            f"(r = {value:.2f})."
                        )
                    })

                # Strong correlation
                elif abs(value) >= 0.7:

                    if value > 0:
                        relationship = (
                            "strong positive"
                        )
                    else:
                        relationship = (
                            "strong negative"
                        )

                    insights.append({
                        "type": "info",
                        "category": "Correlation",
                        "column": (
                            f"{column_a}, {column_b}"
                        ),
                        "title": (
                            f"Strong relationship: "
                            f"{column_a} and {column_b}"
                        ),
                        "message": (
                            f"{column_a} and {column_b} have a "
                            f"{relationship} linear relationship "
                            f"(r = {value:.2f})."
                        )
                    })

        return insights

    # ==================================================
    # IDENTIFIER INSIGHTS
    # ==================================================

    def identifier_insights(self):
        """Identify columns that may be identifiers."""

        insights = []

        identifier_keywords = [
            "id",
            "uuid",
            "email",
            "phone",
            "registration",
            "roll"
        ]

        for column in self.data.columns:

            column_name = str(column).lower()

            if any(
                keyword in column_name
                for keyword in identifier_keywords
            ):

                insights.append({
                    "type": "info",
                    "category": "Feature Intelligence",
                    "column": column,
                    "title": (
                        f"{column} may be an identifier"
                    ),
                    "message": (
                        f"{column} appears to identify individual "
                        "records rather than represent a useful "
                        "predictive feature."
                    )
                })

        return insights

    # ==================================================
    # GENERATE ALL INSIGHTS
    # ==================================================

    def generate(self):
        """Generate all available insights."""

        insights = []

        insights.extend(
            self.missing_value_insights()
        )

        insights.extend(
            self.constant_column_insights()
        )

        insights.extend(
            self.distribution_insights()
        )

        insights.extend(
            self.outlier_insights()
        )

        insights.extend(
            self.correlation_insights()
        )

        insights.extend(
            self.identifier_insights()
        )

        return insights