import streamlit as st
import joblib
import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Flight Delay Predictor",
    page_icon="✈️",
    layout="centered"
)

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("fdm.pkl")

model = load_model()

# -----------------------------
# AIRLINE DATA
# -----------------------------
airline_map = {
    "AA": ("American Airlines", 0),
    "DL": ("Delta Air Lines", 1),
    "UA": ("United Airlines", 2),
    "WN": ("Southwest Airlines", 3),
    "B6": ("JetBlue", 4),
    "AS": ("Alaska Airlines", 5),
    "NK": ("Spirit Airlines", 6),
    "F9": ("Frontier Airlines", 7)
}

# -----------------------------
# TITLE
# -----------------------------
st.title("✈️ Flight Delay Prediction Dashboard")
st.caption("ML-based arrival delay estimation (minutes)")

st.divider()

# -----------------------------
# INPUTS
# -----------------------------
st.subheader("Flight Information")

col1, col2 = st.columns(2)

with col1:
    airline_code = st.selectbox("Airline", list(airline_map.keys()))
    day = st.selectbox("Day of Week", [1,2,3,4,5,6,7])

with col2:
    distance = st.number_input("Distance (miles)", 50, 5000, 500)
    month = st.selectbox("Month", list(range(1,13)))

airline_name, airline_encoded = airline_map[airline_code]

st.divider()

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Delay", use_container_width=True):

    # 399 feature vector workaround
    features = np.zeros((1,399))
    features[0,0] = airline_encoded
    features[0,1] = distance
    features[0,2] = day
    features[0,3] = month

    delay = float(model.predict(features)[0])

    # -------------------------
    # STATUS LOGIC
    # -------------------------
    if delay <= 5:
        status = "On Time"
        color = "green"
    elif delay <= 15:
        status = "Minor Delay"
        color = "orange"
    else:
        status = "Delayed"
        color = "red"

    # -------------------------
    # DISPLAY
    # -------------------------
    st.subheader("Prediction Result")

    if color == "green":
        st.success(f"✅ {status} ({delay:.1f} min)")
    elif color == "orange":
        st.warning(f"⚠️ {status} ({delay:.1f} min)")
    else:
        st.error(f"❌ {status} ({delay:.1f} min)")

    # -------------------------
    # METRICS
    # -------------------------
    c1, c2, c3 = st.columns(3)

    c1.metric("Predicted Delay", f"{delay:.1f} min")
    c2.metric("Airline", airline_name)
    c3.metric("Distance", f"{distance} mi")

    # -------------------------
    # DELAY BAR
    # -------------------------
    st.progress(min(delay/60,1.0))
    st.caption("Delay scale (0–60 min)")

    # -------------------------
    # RISK LEVEL
    # -------------------------
    if delay <= 5:
        risk = "Low"
    elif delay <= 15:
        risk = "Medium"
    else:
        risk = "High"

    st.info(f"Delay Risk Level: **{risk}**")

    # -------------------------
    # STORE HISTORY
    # -------------------------
    if "history" not in st.session_state:
        st.session_state.history = []

    st.session_state.history.append({
        "Airline": airline_name,
        "Distance": distance,
        "Day": day,
        "Month": month,
        "Delay": round(delay,1),
        "Status": status
    })

st.divider()

# -----------------------------
# HISTORY TABLE
# -----------------------------
if "history" in st.session_state and st.session_state.history:

    st.subheader("Recent Predictions")

    df = pd.DataFrame(st.session_state.history[::-1])
    st.dataframe(df, use_container_width=True)