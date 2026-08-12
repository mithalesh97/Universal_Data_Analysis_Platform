import pandas as pd
import numpy as np


class RecommendationEngine:
    """
    Generates intelligent recommendations based on
    dataset structure and quality.
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data

    # ==================================================
    # BASIC DATASET INFORMATION
    # ==================================================

    def numeric_columns(self):
        """Return numerical columns."""

        return list(
            self.data.select_dtypes(
                include=np.number
            ).columns
        )

    def categorical_columns(self):
        """Return categorical columns."""

        return list(
            self.data.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
        )

    # ==================================================
    # DATASET SIZE RECOMMENDATIONS
    # ==================================================

    def dataset_recommendations(self):
        """Recommend actions based on dataset size."""

        recommendations = []

        rows = len(self.data)
        columns = len(self.data.columns)

        if rows == 0:

            recommendations.append({
                "category": "Dataset",
                "priority": "critical",
                "recommendation": (
                    "Load a dataset before performing analysis."
                )
            })

            return recommendations

        if rows < 30:

            recommendations.append({
                "category": "Dataset",
                "priority": "high",
                "recommendation": (
                    "The dataset is small. Interpret statistical "
                    "results cautiously because there are few observations."
                )
            })

        elif rows >= 1000:

            recommendations.append({
                "category": "Dataset",
                "priority": "info",
                "recommendation": (
                    "The dataset contains many observations. "
                    "Consider sampling or aggregation when creating "
                    "visualizations."
                )
            })

        if columns > 30:

            recommendations.append({
                "category": "Dataset",
                "priority": "medium",
                "recommendation": (
                    "The dataset has many features. Consider feature "
                    "selection or dimensionality reduction before "
                    "advanced analysis."
                )
            })

        return recommendations

    # ==================================================
    # MISSING VALUE RECOMMENDATIONS
    # ==================================================

    def missing_value_recommendations(self):
        """Recommend actions for missing values."""

        recommendations = []

        for column in self.data.columns:

            missing_count = int(
                self.data[column].isna().sum()
            )

            if missing_count == 0:
                continue

            missing_percentage = (
                missing_count
                / len(self.data)
                * 100
            )

            if missing_percentage >= 50:

                recommendations.append({
                    "category": "Data Cleaning",
                    "priority": "high",
                    "column": column,
                    "recommendation": (
                        f"Consider removing '{column}' or investigating "
                        f"why {missing_percentage:.1f}% of its values "
                        "are missing."
                    )
                })

            elif missing_percentage >= 20:

                recommendations.append({
                    "category": "Data Cleaning",
                    "priority": "medium",
                    "column": column,
                    "recommendation": (
                        f"Consider imputing missing values in "
                        f"'{column}' using an appropriate strategy."
                    )
                })

            else:

                recommendations.append({
                    "category": "Data Cleaning",
                    "priority": "low",
                    "column": column,
                    "recommendation": (
                        f"'{column}' contains a small number of missing "
                        "values. Consider simple imputation or row removal."
                    )
                })

        return recommendations

    # ==================================================
    # DUPLICATE RECOMMENDATIONS
    # ==================================================

    def duplicate_recommendations(self):
        """Detect duplicate rows."""

        recommendations = []

        duplicate_count = int(
            self.data.duplicated().sum()
        )

        if duplicate_count > 0:

            recommendations.append({
                "category": "Data Cleaning",
                "priority": "medium",
                "recommendation": (
                    f"The dataset contains {duplicate_count} duplicate "
                    "rows. Consider removing duplicates."
                )
            })

        return recommendations

    # ==================================================
    # CONSTANT COLUMN RECOMMENDATIONS
    # ==================================================

    def constant_column_recommendations(self):
        """Find columns with no variation."""

        recommendations = []

        for column in self.data.columns:

            unique_count = self.data[column].nunique(
                dropna=False
            )

            if unique_count <= 1:

                recommendations.append({
                    "category": "Feature Quality",
                    "priority": "high",
                    "column": column,
                    "recommendation": (
                        f"Consider removing '{column}' because it "
                        "contains no useful variation."
                    )
                })

        return recommendations

    # ==================================================
    # VISUALIZATION RECOMMENDATIONS
    # ==================================================

    def visualization_recommendations(self):
        """Recommend useful visualizations."""

        recommendations = []

        numeric = self.numeric_columns()
        categorical = self.categorical_columns()

        if len(numeric) >= 1:

            recommendations.append({
                "category": "Visualization",
                "priority": "high",
                "recommendation": (
                    "Use histograms to understand the distribution "
                    "of numerical variables."
                )
            })

            recommendations.append({
                "category": "Visualization",
                "priority": "medium",
                "recommendation": (
                    "Use box plots to identify potential outliers "
                    "in numerical variables."
                )
            })

        if len(categorical) >= 1 and len(numeric) >= 1:

            recommendations.append({
                "category": "Visualization",
                "priority": "high",
                "recommendation": (
                    "Use bar charts to compare numerical values "
                    "across categorical groups."
                )
            })

        if len(numeric) >= 2:

            recommendations.append({
                "category": "Visualization",
                "priority": "high",
                "recommendation": (
                    "Use a correlation heatmap to examine relationships "
                    "between numerical variables."
                )
            })

            recommendations.append({
                "category": "Visualization",
                "priority": "medium",
                "recommendation": (
                    "Use scatter plots to investigate relationships "
                    "between pairs of numerical variables."
                )
            })

        return recommendations

    # ==================================================
    # STATISTICAL RECOMMENDATIONS
    # ==================================================

    def statistical_recommendations(self):
        """Recommend statistical analysis."""

        recommendations = []

        numeric = self.numeric_columns()

        if len(numeric) >= 1:

            recommendations.append({
                "category": "Statistics",
                "priority": "high",
                "recommendation": (
                    "Calculate mean, median, standard deviation, "
                    "minimum, and maximum for numerical variables."
                )
            })

        if len(numeric) >= 2:

            recommendations.append({
                "category": "Statistics",
                "priority": "high",
                "recommendation": (
                    "Calculate correlations between numerical "
                    "variables to identify potential relationships."
                )
            })

        return recommendations

    # ==================================================
    # DISTRIBUTION RECOMMENDATIONS
    # ==================================================

    def distribution_recommendations(self):
        """Recommend actions for highly skewed variables."""

        recommendations = []

        for column in self.numeric_columns():

            series = self.data[column].dropna()

            if len(series) < 3:
                continue

            skewness = series.skew()

            if pd.isna(skewness):
                continue

            skewness_value = float(
                np.asarray(skewness)
            )

            if abs(skewness_value) >= 1:

                recommendations.append({
                    "category": "Distribution",
                    "priority": "medium",
                    "column": column,
                    "recommendation": (
                        f"'{column}' is strongly skewed "
                        f"(skewness = {skewness_value:.2f}). "
                        "Consider a transformation if required "
                        "by the analysis."
                    )
                })

        return recommendations

    # ==================================================
    # CORRELATION RECOMMENDATIONS
    # ==================================================

    def correlation_recommendations(self):
        """Identify strong correlations."""

        recommendations = []

        numeric = self.data.select_dtypes(
            include=np.number
        )

        if numeric.shape[1] < 2:
            return recommendations

        correlation = numeric.corr()

        values = correlation.to_numpy(
            dtype=float
        )

        columns = list(correlation.columns)

        for i in range(len(columns)):

            for j in range(i + 1, len(columns)):

                value = values[i, j]

                if np.isnan(value):
                    continue

                if abs(value) >= 0.9:

                    recommendations.append({
                        "category": "Correlation",
                        "priority": "high",
                        "column": (
                            f"{columns[i]}, {columns[j]}"
                        ),
                        "recommendation": (
                            f"'{columns[i]}' and '{columns[j]}' "
                            f"have a very strong correlation "
                            f"(r = {value:.2f}). Investigate whether "
                            "they contain redundant information."
                        )
                    })

        return recommendations

    # ==================================================
    # MASTER RECOMMENDATION METHOD
    # ==================================================

    def recommend(self):
        """Generate all recommendations."""

        recommendations = []

        recommendations.extend(
            self.dataset_recommendations()
        )

        recommendations.extend(
            self.missing_value_recommendations()
        )

        recommendations.extend(
            self.duplicate_recommendations()
        )

        recommendations.extend(
            self.constant_column_recommendations()
        )

        recommendations.extend(
            self.visualization_recommendations()
        )

        recommendations.extend(
            self.statistical_recommendations()
        )

        recommendations.extend(
            self.distribution_recommendations()
        )

        recommendations.extend(
            self.correlation_recommendations()
        )

        return recommendations