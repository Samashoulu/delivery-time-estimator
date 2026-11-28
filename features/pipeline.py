"""features/pipeline.py -- feature engineering for the Delivery Time Estimator.

Follows CONTRACT.md section 4 EXACTLY.

Public API
----------
INPUT_COLUMNS            list of the 9 raw input columns
add_features(df)         returns a COPY of df with 8 extra columns
build_pipeline()         returns an UNFITTED sklearn Pipeline
                         ("add_features" -> "encode")

Always run from the repo root so imports look like:
    from features.pipeline import build_pipeline
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42  # contract: seed 42 everywhere (no randomness used here)
EARTH_RADIUS_KM = 6371.0

# The 9 input columns (everything except order_id and the target).
INPUT_COLUMNS = [
    "order_timestamp",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "weather",
    "traffic_level",
    "vehicle_type",
    "courier_rating",
]

# traffic_level -> number (contract: low=1, medium=2, high=3, jam=4)
TRAFFIC_MAP = {"low": 1, "medium": 2, "high": 3, "jam": 4}

# Rush hours defined by the contract.
RUSH_HOURS = {12, 13, 18, 19, 20}

# The 8 new columns that add_features() adds.
NEW_COLUMNS = [
    "distance_haversine_km",
    "distance_manhattan_km",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "traffic_level_num",
    "distance_x_traffic",
]

# Column groups used by the ColumnTransformer in build_pipeline().
SCALE_COLS = [
    "courier_rating",
    "distance_haversine_km",
    "distance_manhattan_km",
    "distance_x_traffic",
    "traffic_level_num",
    "hour",
    "day_of_week",
]
PASSTHROUGH_COLS = ["is_weekend", "is_rush_hour"]
ONEHOT_COLS = ["weather", "vehicle_type"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a COPY of ``df`` with the 8 engineered columns added.

    The input df is never modified. ``order_id`` and the target may or may not
    be present; they are ignored (and kept as-is if present).
    """
    out = df.copy()

    # ---- distances -------------------------------------------------------
    lat1 = out["pickup_lat"].astype(float)
    lon1 = out["pickup_lon"].astype(float)
    lat2 = out["dropoff_lat"].astype(float)
    lon2 = out["dropoff_lon"].astype(float)

    # Haversine distance in km (Earth radius 6371)
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2.0) ** 2
    out["distance_haversine_km"] = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    # Manhattan-style distance:
    # abs(dlat)*111.0 + abs(dlon)*111.0*cos(radians(mean_lat))
    mean_lat = (lat1 + lat2) / 2.0
    out["distance_manhattan_km"] = (
        (lat2 - lat1).abs() * 111.0
        + (lon2 - lon1).abs() * 111.0 * np.cos(np.radians(mean_lat))
    )

    # ---- time features ---------------------------------------------------
    ts = pd.to_datetime(out["order_timestamp"])
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)  # 0=Monday ... 6=Sunday
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_rush_hour"] = out["hour"].isin(RUSH_HOURS).astype(int)

    # ---- traffic ---------------------------------------------------------
    out["traffic_level_num"] = out["traffic_level"].map(TRAFFIC_MAP)
    out["distance_x_traffic"] = out["distance_haversine_km"] * out["traffic_level_num"]

    return out


def build_pipeline() -> Pipeline:
    """Return an UNFITTED Pipeline: add_features -> encode.

    Accepts a raw DataFrame with the 9 input columns and outputs a numeric
    matrix. ``remainder="drop"`` removes raw lat/lon, timestamp, order_id and
    the target.
    """
    encode = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_COLS),
            ("passthrough", "passthrough", PASSTHROUGH_COLS),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ONEHOT_COLS,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("add_features", FunctionTransformer(add_features)),
            ("encode", encode),
        ]
    )
