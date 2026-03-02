import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="Crime Intelligence Dashboard", layout="wide")
st.title("IN Crime Intelligence & ANN Prediction Dashboard")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Crimes.csv")

df_crimes = load_data()

# --------------------------------------------------
# DEFINE TARGET COLUMN
# --------------------------------------------------
target_column = "TOTAL IPC CRIMES"

# --------------------------------------------------
# ENCODE CATEGORICAL COLUMNS (SAME AS TRAINING)
# --------------------------------------------------
categorical_cols = df_crimes.select_dtypes(include=['object']).columns

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_crimes[col] = le.fit_transform(df_crimes[col])
    encoders[col] = le

# --------------------------------------------------
# LOAD MODEL & SCALER
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model("final_ann_model.keras")
    scaler = joblib.load("standard_scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------
st.sidebar.header("Filter Data")

years = sorted(df_crimes["YEAR"].unique())
states_original = load_data()["STATE/UT"].unique()

selected_year = st.sidebar.selectbox("Select Year", years)
selected_state_original = st.sidebar.selectbox("Select State", sorted(states_original))

# Encode selected state
selected_state = encoders["STATE/UT"].transform([selected_state_original])[0]

# --------------------------------------------------
# FILTER DATA
# --------------------------------------------------
filtered_data = df_crimes[
    (df_crimes["YEAR"] == selected_year) &
    (df_crimes["STATE/UT"] == selected_state)
]

if filtered_data.empty:
    st.warning("No data available for selected filters.")
else:

    # -----------------------------
    # SHOW ACTUAL VALUE
    # -----------------------------
    actual_value = filtered_data[target_column].values[0]

    st.subheader("Actual Total Crimes")
    st.metric(label="Actual Crimes", value=f"{actual_value:,}")

    # -----------------------------
    # PREPARE MODEL INPUT
    # -----------------------------
    model_input = filtered_data.copy()

    # Drop YEAR (not used in training)
    model_input = model_input.drop(columns=["YEAR"])

    # Drop target column
    model_input = model_input.drop(columns=[target_column])

    # Scale
    X_scaled = scaler.transform(model_input)

    # Predict
    prediction = model.predict(X_scaled)

    predicted_value = int(prediction[0][0])

    # -----------------------------
    # SHOW PREDICTION
    # -----------------------------
    st.subheader("Predicted Crimes (ANN Model)")
    st.metric(label="Predicted Crimes", value=f"{predicted_value:,}")