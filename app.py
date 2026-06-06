import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection")
st.markdown("Detect fraudulent transactions using Isolation Forest")

# ---------------------------
# Load Model
# ---------------------------
try:
    model = joblib.load("model/isolation_forest.pkl")
    scaler = joblib.load("model/scaler.pkl")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------------------
# Upload File
# ---------------------------
uploaded_file = st.file_uploader(
    "Upload Transaction Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset Overview
        st.subheader("📊 Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())

        st.dataframe(df.head())

        # Remove target column if present
        if "Class" in df.columns:
            X = df.drop("Class", axis=1)
        else:
            X = df.copy()

        # Scaling
        X_scaled = scaler.transform(X)

        # Prediction
        predictions = model.predict(X_scaled)

        labels = pd.Series(predictions).map({
            1: "Normal",
            -1: "Fraud"
        })

        result = df.copy()
        result["Prediction"] = labels

        # Metrics
        fraud_count = (result["Prediction"] == "Fraud").sum()
        normal_count = (result["Prediction"] == "Normal").sum()

        st.subheader("📈 Prediction Summary")

        c1, c2 = st.columns(2)

        with c1:
            st.metric("Normal Transactions", normal_count)

        with c2:
            st.metric("Fraud Transactions", fraud_count)

        # Results Table
        st.subheader("📝 Prediction Results")
        st.dataframe(result)

        # Distribution Chart
        st.subheader("📊 Prediction Distribution")

        chart_data = (
            result["Prediction"]
            .value_counts()
            .reset_index()
        )

        chart_data.columns = [
            "Transaction Type",
            "Count"
        ]

        fig = px.pie(
            chart_data,
            names="Transaction Type",
            values="Count",
            title="Fraud vs Normal Transactions"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Fraud Records Only
        st.subheader("🚨 Detected Fraud Transactions")

        fraud_df = result[
            result["Prediction"] == "Fraud"
        ]

        if len(fraud_df) > 0:
            st.dataframe(fraud_df)
        else:
            st.success("No fraud transactions detected.")

        # Download Results
        csv = result.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Results",
            data=csv,
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")