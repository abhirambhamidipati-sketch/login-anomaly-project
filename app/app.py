# app/app.py
import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(page_title="Login Anomaly Dashboard", layout="wide")

st.title("🔍 Login Anomaly Detection Dashboard")

# Load data
scores_path = "data/anomaly_scores.parquet"
try:
    df = pd.read_parquet(scores_path)
except Exception as e:
    st.error(f"Could not load data from {scores_path}. Run train_model.py first.")
    st.stop()

st.subheader("📊 Anomaly Scores Overview")
st.write(df.head())

# Show anomaly distribution
st.markdown("### Anomaly Score Distribution")
chart = (
    alt.Chart(df)
    .mark_bar()
    .encode(
        x=alt.X("anomaly_score", bin=alt.Bin(maxbins=30), title="Anomaly Score"),
        y="count()",
        color="is_anomaly:N"
    )
)
st.altair_chart(chart, use_container_width=True)

# Filter to see anomalies
anomalies = df[df["is_anomaly"] == 1]
st.markdown("### 🚨 Detected Anomalies")
st.dataframe(anomalies)

if len(anomalies) == 0:
    st.success("✅ No anomalies detected.")
else:
    st.warning(f"⚠️ {len(anomalies)} anomalies found.")
