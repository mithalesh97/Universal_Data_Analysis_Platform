import pandas as pd
import plotly.express as px


class VisualizationEngine:
    """Creates interactive visualizations from a DataFrame."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    # --------------------------------------------------
    # HISTOGRAM
    # --------------------------------------------------

    def histogram(self, column):

        return px.histogram(
            self.data,
            x=column,
            title=f"Distribution of {column}",
            marginal="box"
        )

    # --------------------------------------------------
    # BOX PLOT
    # --------------------------------------------------

    def box_plot(self, column):

        return px.box(
            self.data,
            y=column,
            title=f"Box Plot of {column}"
        )

    # --------------------------------------------------
    # SCATTER PLOT
    # --------------------------------------------------

    def scatter_plot(self, x_column, y_column):

        return px.scatter(
            self.data,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}"
        )

    # --------------------------------------------------
    # BAR CHART
    # --------------------------------------------------

    def bar_chart(self, column):

        counts = (
            self.data[column]
            .value_counts()
            .reset_index()
        )

        counts.columns = [
            column,
            "Count"
        ]

        return px.bar(
            counts,
            x=column,
            y="Count",
            title=f"Distribution of {column}"
        )

    # --------------------------------------------------
    # PIE CHART
    # --------------------------------------------------

    def pie_chart(self, column):

        counts = (
            self.data[column]
            .value_counts()
            .reset_index()
        )

        counts.columns = [
            column,
            "Count"
        ]

        return px.pie(
            counts,
            names=column,
            values="Count",
            title=f"Distribution of {column}"
        )

    # --------------------------------------------------
    # LINE CHART
    # --------------------------------------------------

    def line_chart(self, x_column, y_column):

        return px.line(
            self.data,
            x=x_column,
            y=y_column,
            title=f"{y_column} over {x_column}"
        )

    # --------------------------------------------------
    # CORRELATION HEATMAP
    # --------------------------------------------------

    def correlation_heatmap(self):

        numeric = self.data.select_dtypes(
            include="number"
        )

        if numeric.empty:
            return None

        correlation = numeric.corr()

        return px.imshow(
            correlation,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Heatmap"
        )