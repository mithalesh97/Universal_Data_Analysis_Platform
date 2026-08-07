import pandas as pd
import numpy as np


class DataCleaner:
    """Handles data cleaning operations."""

    def __init__(self, data: pd.DataFrame):
        self.original_data = data.copy()
        self.data = data.copy()

    def remove_duplicates(self):
        """Remove duplicate rows."""

        before = len(self.data)

        self.data = self.data.drop_duplicates()

        removed = before - len(self.data)

        return removed

    def handle_missing_values(self, strategy="none"):
        """
        Handle missing values.

        Strategies:
        - none
        - drop
        - mean
        - median
        - mode
        """

        if strategy == "none":
            return 0

        before = self.data.isnull().sum().sum()

        if strategy == "drop":

            self.data = self.data.dropna()

        elif strategy == "mean":

            numeric_columns = self.data.select_dtypes(
                include=np.number
            ).columns

            for column in numeric_columns:
                self.data[column] = self.data[column].fillna(
                    self.data[column].mean()
                )

        elif strategy == "median":

            numeric_columns = self.data.select_dtypes(
                include=np.number
            ).columns

            for column in numeric_columns:
                self.data[column] = self.data[column].fillna(
                    self.data[column].median()
                )

        elif strategy == "mode":

            for column in self.data.columns:

                mode = self.data[column].mode()

                if not mode.empty:
                    self.data[column] = self.data[column].fillna(
                        mode.iloc[0]
                    )

        else:
            raise ValueError(
                f"Unknown missing-value strategy: {strategy}"
            )

        after = self.data.isnull().sum().sum()

        return int(before - after)

    def remove_constant_columns(self):
        """Remove columns containing only one unique value."""

        constant_columns = []

        for column in self.data.columns:

            if self.data[column].nunique(dropna=False) <= 1:
                constant_columns.append(column)

        self.data = self.data.drop(
            columns=constant_columns
        )

        return constant_columns

    def remove_outliers(self):
        """Remove rows containing IQR-based outliers."""

        numeric_columns = self.data.select_dtypes(
            include=np.number
        ).columns

        if len(numeric_columns) == 0:
            return 0

        mask = pd.Series(
            True,
            index=self.data.index
        )

        for column in numeric_columns:

            series = self.data[column].dropna()

            if series.empty:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            if iqr == 0:
                continue

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            column_mask = (
                (self.data[column] >= lower_bound) &
                (self.data[column] <= upper_bound)
            )

            mask &= column_mask | self.data[column].isna()

        before = len(self.data)

        self.data = self.data[mask]

        return before - len(self.data)

    def get_clean_data(self):
        """Return the cleaned dataset."""

        return self.data.copy()

    def reset(self):
        """Restore the original dataset."""

        self.data = self.original_data.copy()