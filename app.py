import plotly.express as px
import streamlit as st
import pandas as pd

from src.loader import DataLoader
from src.quality import DataQualityAnalyzer
from src.cleaner import DataCleaner
from src.statistics import StatisticsEngine
from src.visualizer import VisualizationEngine
from src.recommendations import VisualizationRecommender
from src.feature_intelligence import FeatureIntelligence
from src.insights import InsightEngine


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

        quality = DataQualityAnalyzer(df)

        cleaner = DataCleaner(df)

        st.success("Dataset loaded successfully!")

        # -------------------------
        # Dataset Overview
        # -------------------------

        st.header("Dataset Overview")

        rows, columns = df.shape

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Rows", rows)

        with col2:
            st.metric("Columns", columns)

        with col3:
            missing = int(quality.total_missing_values())
            st.metric("Missing Values", missing)

        with col4:
            duplicates = int(quality.duplicate_rows())
            st.metric("Duplicate Rows", duplicates)
        # -------------------------
        # Data Quality
        # -------------------------

        st.header("🔎 Data Quality")

        quality_score = quality.quality_score()

        if quality_score >= 90:
            st.success(f"Excellent Data Quality: {quality_score}/100")

        elif quality_score >= 70:
            st.warning(f"Good Data Quality: {quality_score}/100")

        else:
            st.error(f"Poor Data Quality: {quality_score}/100")


        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Missing Values",
                quality.total_missing_values()
            )

        with col2:
            st.metric(
                "Duplicate Rows",
                quality.duplicate_rows()
            )

        with col3:
            st.metric(
                "Constant Columns",
                len(quality.constant_columns())
            )

        with col4:
            st.metric(
                "Potential Outliers",
                quality.total_outliers()
            )

            st.subheader("⚠️ Issues Found")

        constant_columns = quality.constant_columns()

        if constant_columns:
            st.warning(
                f"Constant columns: {', '.join(constant_columns)}"
            )
        else:
            st.success("No constant columns detected.")


        missing = quality.missing_values()

        missing = missing[missing > 0]

        if not missing.empty:

            st.warning("Columns containing missing values:")

            st.dataframe(
                missing.rename("Missing Values"),
                use_container_width=True
            )

        else:
            st.success("No missing values detected.")


        outliers = quality.outliers()

        outliers = {
            column: count
            for column, count in outliers.items()
            if count > 0
        }

        if outliers:

            st.warning("Potential outliers detected:")

            outlier_df = pd.DataFrame(
                list(outliers.items()),
                columns=["Column", "Outliers"]
            )

            st.dataframe(
                outlier_df,
                use_container_width=True
            )

        else:
            st.success("No potential outliers detected.")    
        # -------------------------
        # Statistical Analysis
        # -------------------------

        st.header("📊 Statistical Analysis")

        statistics = StatisticsEngine(df)
        st.subheader("Variable Types")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Numerical",
                len(statistics.numeric_columns())
            )

        with col2:
            st.metric(
                "Categorical",
                len(statistics.categorical_columns())
            )

        with col3:
            st.metric(
                "Boolean",
                len(statistics.boolean_columns())
            )

        with col4:
            st.metric(
                "Datetime",
                len(statistics.datetime_columns())
            )
            st.subheader("Descriptive Statistics")

        descriptive = statistics.descriptive_statistics()

        if not descriptive.empty:

            st.dataframe(
                descriptive,
                use_container_width=True
            )

        else:

            st.info(
                "No numerical columns found."
            )
            st.subheader("Mode")

        mode = statistics.mode()

        st.dataframe(
            mode.rename("Mode"),
            use_container_width=True
        )
        st.subheader("Covariance Matrix")

        covariance = statistics.covariance_matrix()

        if not covariance.empty:

            st.dataframe(
                covariance,
                use_container_width=True
            )

        else:

            st.info(
                "Not enough numerical columns."
            )
            st.subheader("Correlation Matrix")

        correlation = statistics.correlation_matrix()

        if not correlation.empty:

            st.dataframe(
                correlation,
                use_container_width=True
            )

        else:

            st.info(
                "Not enough numerical columns."
            )
        if not correlation.empty:

            fig = px.imshow(
                correlation,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Heatmap"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )
        # -------------------------
        # Visualization
        # -------------------------
        
        visualizer = VisualizationEngine(df)
        st.header("📈 Data Visualization")
        chart_type = st.selectbox(
            "Choose Visualization",
            [
                "Histogram",
                "Box Plot",
                "Scatter Plot",
                "Bar Chart",
                "Pie Chart",
                "Line Chart",
                "Correlation Heatmap"
            ]
        )
        numeric_columns = statistics.numeric_columns()
        categorical_columns = statistics.categorical_columns()

        if chart_type == "Histogram":

            if numeric_columns:

                column = st.selectbox(
                    "Select numerical column",
                    numeric_columns
                )

                fig = visualizer.histogram(column)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No numerical columns available."
                )
        elif chart_type == "Box Plot":

            if numeric_columns:

                column = st.selectbox(
                    "Select numerical column",
                    numeric_columns
                )

                fig = visualizer.box_plot(column)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No numerical columns available."
                )
        elif chart_type == "Scatter Plot":

            if len(numeric_columns) >= 2:

                x_column = st.selectbox(
                    "X-axis",
                    numeric_columns
                )

                y_column = st.selectbox(
                    "Y-axis",
                    numeric_columns,
                    index=1
                )

                fig = visualizer.scatter_plot(
                    x_column,
                    y_column
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "You need at least two numerical columns."
                )

        elif chart_type == "Bar Chart":

            if categorical_columns:

                column = st.selectbox(
                    "Select categorical column",
                    categorical_columns
                )

                fig = visualizer.bar_chart(column)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No categorical columns available."
                )
        elif chart_type == "Pie Chart":

            if categorical_columns:

                column = st.selectbox(
                    "Select categorical column",
                    categorical_columns
                )

                fig = visualizer.pie_chart(column)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "No categorical columns available."
                )
        elif chart_type == "Line Chart":

            if numeric_columns:

                x_column = st.selectbox(
                    "X-axis",
                    df.columns
                )

                y_column = st.selectbox(
                    "Y-axis",
                    numeric_columns
                )

                fig = visualizer.line_chart(
                    x_column,
                    y_column
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
        elif chart_type == "Correlation Heatmap":

            fig = visualizer.correlation_heatmap()

            if fig:

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "Not enough numerical data."
                )
        recommender = VisualizationRecommender(df)
        st.subheader("💡 Recommended Visualizations")

        recommendations = recommender.recommend()

        if recommendations:

            for recommendation in recommendations:

                st.write(
                    f"✓ {recommendation}"
                )

        else:

            st.info(
                "No visualization recommendations available."
            )
        # -------------------------
        # Feature Intelligence
        # -------------------------
        features = FeatureIntelligence(df)
        st.header("🧠 Feature Intelligence")

        feature_analysis = features.analyze()

        st.dataframe(
            feature_analysis,
            use_container_width=True
        )

        st.subheader("📋 Feature Summary")

        role_counts = feature_analysis["Role"].value_counts()

        st.dataframe(
            role_counts.rename("Number of Columns"),
            use_container_width=True
        )
        st.subheader("⚠️ Feature Warnings")

        for _, row in feature_analysis.iterrows():

            if row["Missing %"] > 30:

                st.warning(
                    f"{row['Column']} has "
                    f"{row['Missing %']}% missing values."
                )

            if row["Role"] == "Identifier":

                st.info(
                    f"{row['Column']} appears to be an identifier "
                    "and may not be useful as a predictive feature."
                )

            if row["Quality Score"] < 70:

                st.warning(
                    f"{row['Column']} has a low feature-quality "
                    f"score: {row['Quality Score']}/100"
                )
        insight_engine = InsightEngine(df)
        st.header("🧠 Automated Insights")

        insights = insight_engine.generate()
        if not insights:

            st.info(
                "No significant insights detected."
            )

        else:

            for insight in insights:

                if insight["type"] == "warning":

                    st.warning(
                        f"**{insight['title']}**  \n"
                        f"{insight['message']}"
                    )

                elif insight["type"] == "important":

                    st.error(
                        f"**{insight['title']}**  \n"
                        f"{insight['message']}"
                    )

                else:

                    st.info(
                        f"**{insight['title']}**  \n"
                        f"{insight['message']}"
                    )
        # -------------------------
        # Data Cleaning
        # -------------------------

        st.header("🧹 Data Cleaning")

        st.write(
            "Choose how DataLab should clean the dataset."
        )
        missing_strategy = st.selectbox(
            "Missing Value Strategy",
            [
                "Do Nothing",
                "Drop Rows",
                "Fill Numeric Values with Mean",
                "Fill Numeric Values with Median",
                "Fill Values with Mode"
            ]
        )
        strategy_map = {
            "Do Nothing": "none",
            "Drop Rows": "drop",
            "Fill Numeric Values with Mean": "mean",
            "Fill Numeric Values with Median": "median",
            "Fill Values with Mode": "mode"
        }

        selected_strategy = strategy_map[missing_strategy]

        remove_duplicates = st.checkbox(
            "Remove duplicate rows"
        )

        remove_constant = st.checkbox(
            "Remove constant columns"
        )

        remove_outlier = st.checkbox(
            "Remove potential outliers"
        )
        if st.button("🧹 Clean Dataset"):

            cleaner = DataCleaner(df)

            removed_duplicates = 0
            filled_missing = 0
            removed_constants = []
            removed_outliers = 0

            # Missing values
            if selected_strategy != "none":

                filled_missing = cleaner.handle_missing_values(
                    selected_strategy
                )

            # Duplicates
            if remove_duplicates:

                removed_duplicates = cleaner.remove_duplicates()

            # Constant columns
            if remove_constant:

                removed_constants = (
                    cleaner.remove_constant_columns()
                )

            # Outliers
            if remove_outlier:

                removed_outliers = cleaner.remove_outliers()

            cleaned_df = cleaner.get_clean_data()

            st.subheader("Before vs After")

            comparison_col1, comparison_col2 = st.columns(2)

            with comparison_col1:

                st.write("Original Dataset")

                st.write(
                    f"Rows: {len(df)}"
                )

                st.write(
                    f"Columns: {len(df.columns)}"
                )

            with comparison_col2:

                st.write("Cleaned Dataset")

                st.write(
                    f"Rows: {len(cleaned_df)}"
                )

                st.write(
                    f"Columns: {len(cleaned_df.columns)}"
                )

                st.success("Dataset cleaned successfully!")

                st.subheader("Cleaning Summary")

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Missing Values Handled",
                        filled_missing
                    )

                with col2:
                    st.metric(
                        "Duplicates Removed",
                        removed_duplicates
                    )

                with col3:
                    st.metric(
                        "Columns Removed",
                        len(removed_constants)
                    )

                with col4:
                    st.metric(
                        "Outlier Rows Removed",
                        removed_outliers
                    )

                st.subheader("Cleaned Dataset")

                st.dataframe(
                    cleaned_df,
                    use_container_width=True
                )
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

        data_types = loader.get_data_types()
        if data_types is None:
            data_types = pd.Series(df.dtypes.astype(str).values, index=df.columns)

        missing_values = loader.get_missing_values()
        if missing_values is None:
            missing_values = pd.Series(df.isna().sum().values, index=df.columns)
        else:
            missing_values = missing_values.reindex(df.columns).fillna(0)

        column_info = pd.DataFrame({
            "Column": loader.get_columns(),
            "Data Type": pd.Series(data_types).astype(str).values,
            "Missing Values": missing_values.values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Unable to load the dataset: {e}"
        )