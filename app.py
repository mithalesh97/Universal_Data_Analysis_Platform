import streamlit as st
import pandas as pd

from src.loader import DataLoader


st.set_page_config(
    page_title="DataLab",
    page_icon="📊",
    layout="wide"
)


st.title("📊 DataLab")
st.subheader("Universal Data Analysis Platform")

st.write(
    "Upload a CSV dataset and explore its structure."
)


# Create file uploader
uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    loader = DataLoader()

    try:
        df = loader.load_csv(uploaded_file)

        st.success("Dataset loaded successfully!")

        # -------------------------
        # Dataset Overview
        # -------------------------

        st.header("Dataset Overview")

        rows, columns = loader.get_shape()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Rows", rows)

        with col2:
            st.metric("Columns", columns)

        with col3:
            missing = int(loader.get_missing_values().sum())
            st.metric("Missing Values", missing)

        with col4:
            duplicates = int(loader.get_duplicate_count())
            st.metric("Duplicate Rows", duplicates)

        # -------------------------
        # Dataset Preview
        # -------------------------

        st.header("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # -------------------------
        # Column Information
        # -------------------------

        st.header("Column Information")

        column_info = pd.DataFrame({
            "Column": loader.get_columns(),
            "Data Type": loader.get_data_types().astype(str).values,
            "Missing Values": loader.get_missing_values().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Unable to load the dataset: {e}"
        )