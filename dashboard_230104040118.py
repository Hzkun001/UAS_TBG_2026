import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import plotly.express as px

st.set_page_config(page_title="Hospital Dashboard")

# ============================================
# Load Data
# ============================================

base_path = "output"

patient_total = pd.read_parquet(
    f"{base_path}/patient_total"
)

patient_time = pd.read_parquet(
    f"{base_path}/patient_time"
)

ml_data = pd.read_parquet(
    f"{base_path}/ml_data"
)

# ============================================
# Sidebar
# ============================================

room = st.sidebar.selectbox(
    "Pilih Ruangan",
    ["All"] + list(ml_data["room"].unique())
)

# ============================================
# Filter
# ============================================

if room != "All":
    ml_filtered = ml_data[
        ml_data["room"] == room
    ]

    trend_filtered = patient_time[
        patient_time["room"] == room
    ]
else:
    ml_filtered = ml_data
    trend_filtered = patient_time

# ============================================
# KPI
# ============================================

total_patient = ml_filtered["patient_count"].sum()

st.title("Smart Hospital Monitoring")

st.metric(
    "Total Pasien",
    int(total_patient)
)

# ============================================
# Trend Graph
# ============================================

fig = px.line(
    trend_filtered,
    x="interval_15",
    y="avg_patient",
    color="room",
    title="Tren Pasien"
)

st.plotly_chart(fig)

# ============================================
# Machine Learning
# ============================================

X = ml_filtered[["hour"]]
y = ml_filtered["patient_count"]

model = LinearRegression()
model.fit(X, y)

hour_input = st.slider(
    "Prediksi Jam",
    0,
    23,
    12
)

prediction = model.predict(
    [[hour_input]]
)

st.subheader("Prediksi Jumlah Pasien")

st.success(
    f"Jam {hour_input}: {prediction[0]:.2f} pasien"
)