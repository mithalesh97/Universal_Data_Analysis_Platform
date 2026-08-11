import pandas as pd
import numpy as np


class VisualizationRecommender:
    """Recommends visualizations based on dataset structure."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def numeric_columns(self):

        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    def categorical_columns(self):

        return self.data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

    def datetime_columns(self):

        return self.data.select_dtypes(
            include=["datetime"]
        ).columns.tolist()

    def recommend(self):

        recommendations = []

        numeric = self.numeric_columns()
        categorical = self.categorical_columns()
        datetime = self.datetime_columns()

        # Numerical analysis
        if len(numeric) >= 1:

            recommendations.append(
                "Histogram"
            )

            recommendations.append(
                "Box Plot"
            )

        # Relationship analysis
        if len(numeric) >= 2:

            recommendations.append(
                "Scatter Plot"
            )

            recommendations.append(
                "Correlation Heatmap"
            )

        # Categorical analysis
        if categorical:

            recommendations.append(
                "Bar Chart"
            )

            recommendations.append(
                "Pie Chart"
            )

        # Time series
        if datetime and numeric:

            recommendations.append(
                "Line Chart"
            )

        return recommendations