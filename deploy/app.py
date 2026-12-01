"""deploy/app.py -- Streamlit UI for the Delivery Time Estimator.

Start the API first (terminal 1, from repo root):
    uvicorn deploy.api:app --reload
Then the UI (terminal 2):
    streamlit run deploy/app.py

The UI only collects the 9 input columns and calls POST http://localhost:8000/predict.
"""
import json
import os
import sys
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # the saved model needs `features.pipeline` importable
    sys.path.insert(0, str(REPO_ROOT))

# Default = local API (CONTRACT.md section 6). Can be overridden with an API_URL
# environment variable / Streamlit secret, e.g. when the API is hosted somewhere.
API_URL = os.environ.get("API_URL", "http://localhost:8000/predict")
METRICS_PATH = REPO_ROOT / "modeling" / "metrics.json"
MODEL_PATH = REPO_ROOT / "modeling" / "best_model.joblib"

# Allowed values come from CONTRACT.md section 2.
WEATHER = ["clear", "cloudy", "rain", "fog", "storm"]
TRAFFIC = ["low", "medium", "high", "jam"]
VEHICLE = ["bike", "scooter", "car"]

st.set_page_config(page_title="Delivery Time Estimator", page_icon="🛵", layout="wide")



@st.cache_resource
def load_local_model():
    """Standalone mode (used on Streamlit Community Cloud, where no separate API runs):
    load the SAME saved model the API would serve. Still no feature code here."""
    import joblib

    return joblib.load(MODEL_PATH)


def predict_local(payload: dict) -> float:
    from features.pipeline import INPUT_COLUMNS

    row = pd.DataFrame([payload])[INPUT_COLUMNS]
    return round(float(load_local_model().predict(row)[0]), 1)


# ---------------------------------------------------------------- sidebar: metrics
with st.sidebar:
    st.header("Model performance")
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        st.caption(f"Best model: **{metrics['best_model']}** (selected by {metrics['metric_for_selection'].upper()})")
        table = pd.DataFrame(metrics["models"]).T.rename(columns={"mae": "MAE (min)", "rmse": "RMSE (min)"})
        st.dataframe(table.round(2))
        st.caption("MAE = average error in minutes. RMSE punishes big misses.")
    else:
        st.info("modeling/metrics.json not found yet (modeling team delivers it in Week 3).")

# ---------------------------------------------------------------- main form
st.title("🛵 Delivery Time Estimator")
st.write("Enter the order details and get an estimated delivery time.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Route")
    pickup_lat = st.number_input("Pickup latitude", -90.0, 90.0, 12.9716, format="%.5f")
    pickup_lon = st.number_input("Pickup longitude", -180.0, 180.0, 77.5946, format="%.5f")
    dropoff_lat = st.number_input("Dropoff latitude", -90.0, 90.0, 12.9352, format="%.5f")
    dropoff_lon = st.number_input("Dropoff longitude", -180.0, 180.0, 77.6245, format="%.5f")
with col2:
    st.subheader("Conditions")
    order_date = st.date_input("Order date", value=date.today())
    order_time = st.time_input("Order time", value=time(13, 0))
    weather = st.selectbox("Weather", WEATHER)
    traffic = st.selectbox("Traffic level", TRAFFIC, index=1)
    vehicle = st.selectbox("Vehicle type", VEHICLE)
    rating = st.slider("Courier rating", 1.0, 5.0, 4.5, step=0.1)

# Simple map of the route (st.map needs columns named lat / lon).
st.map(pd.DataFrame({"lat": [pickup_lat, dropoff_lat], "lon": [pickup_lon, dropoff_lon]}))

if st.button("Estimate delivery time", type="primary"):
    payload = {
        "order_timestamp": datetime.combine(order_date, order_time).strftime("%Y-%m-%d %H:%M:%S"),
        "pickup_lat": pickup_lat,
        "pickup_lon": pickup_lon,
        "dropoff_lat": dropoff_lat,
        "dropoff_lon": dropoff_lon,
        "weather": weather,
        "traffic_level": traffic,
        "vehicle_type": vehicle,
        "courier_rating": rating,
    }
    try:
        resp = requests.post(API_URL, json=payload, timeout=10)
        if resp.status_code == 200:
            minutes = resp.json()["estimated_minutes"]
            st.metric("Estimated delivery time", f"{minutes:.1f} minutes")
        elif resp.status_code == 422:
            st.error("The API rejected the input:")
            st.json(resp.json())
        else:
            st.error(f"API error {resp.status_code}: {resp.text}")
    except requests.exceptions.ConnectionError:
        # No API running (e.g. hosted on Streamlit Cloud): use the saved model directly.
        if MODEL_PATH.exists():
            minutes = predict_local(payload)
            st.metric("Estimated delivery time", f"{minutes:.1f} minutes")
            st.caption("Standalone mode: no API found, so the app used modeling/best_model.joblib directly.")
        else:
            st.error("Cannot reach the API and no saved model was found. Start the API with: "
                     "`uvicorn deploy.api:app --reload` (from the repo root).")
    except requests.exceptions.Timeout:
        st.error("The API took too long to answer.")
