import pandas as pd


class DataLoader:
    """Handles loading and basic inspection of datasets."""

    def __init__(self):
        self.data = None
        self.file_name = None

    def load_csv(self, uploaded_file):
        """Load a CSV file into a Pandas DataFrame."""

        self.file_name = uploaded_file.name
        self.data = pd.read_csv(uploaded_file)

        return self.data

    def get_shape(self):
        """Return number of rows and columns."""

        if self.data is None:
            return None

        return self.data.shape

    def get_columns(self):
        """Return column names."""

        if self.data is None:
            return []

        return self.data.columns.tolist()

    def get_data_types(self):
        """Return data types of all columns."""

        if self.data is None:
            return None

        return self.data.dtypes

    def get_missing_values(self):
        """Return missing-value count for each column."""

        if self.data is None:
            return None

        return self.data.isnull().sum()

    def get_duplicate_count(self):
        """Return number of duplicate rows."""

        if self.data is None:
            return 0

        return self.data.duplicated().sum()