"""data/clean_data.py -- map a raw delivery dataset onto the canonical schema.

Run from the repo root:
    python data/clean_data.py --raw data/raw/<file>.csv --preset kaggle_food_delivery
    python data/clean_data.py --raw data/sample_data.csv --preset canonical \
        --out data/processed/cleaned_data.csv

HOW TO ADAPT TO YOUR REAL DATASET
---------------------------------
All dataset-specific knowledge lives in the PRESETS dictionary below. Pick the
closest preset (or copy one), then edit its `columns` and `categories` entries.
The rest of the cleaning code never changes.

CONTRACT RULES (CONTRACT.md section 2)
  * exact column names, all text lowercase, no missing values
  * delivery_time_minutes between 5 and 180, courier_rating 1-5, valid lat/lon
  * If the real dataset LACKS a column or category, tell the lead BEFORE
    inventing values. This script never invents data: rows with missing values
    are dropped, and unmapped categories are reported (and dropped).
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Canonical schema (from CONTRACT.md section 2) -- do not change.
# ---------------------------------------------------------------------------
CANONICAL_COLUMNS = [
    "order_id",
    "order_timestamp",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "weather",
    "traffic_level",
    "vehicle_type",
    "courier_rating",
    "delivery_time_minutes",
]
ALLOWED = {
    "weather": ["clear", "cloudy", "rain", "fog", "storm"],
    "traffic_level": ["low", "medium", "high", "jam"],
    "vehicle_type": ["bike", "scooter", "car"],
}
TARGET = "delivery_time_minutes"
TIME_RANGE = (5, 180)
RATING_RANGE = (1.0, 5.0)

# ---------------------------------------------------------------------------
# PRESETS -- the only part you edit for a new dataset.
#
# columns:     canonical name -> raw column name
#              (order_id may be None: ids are then generated, which is fine
#               because an id is only an identifier, never a feature)
# timestamp:   either {"column": name}  (one raw column with date+time)
#              or      {"date": name, "time": name, "date_format": "%d-%m-%Y"}
# categories:  canonical column -> {raw lowercase value -> canonical value}
# target_cleaner: optional function that turns the raw target into a number
#              (e.g. "(min) 24" -> 24)
# drop_zero_coords: drop rows whose coordinates are exactly 0 (a common
#              "missing" placeholder in delivery datasets)
# ---------------------------------------------------------------------------
PRESETS = {
    # Data already in the canonical schema (e.g. data/sample_data.csv).
    "canonical": {
        "columns": {c: c for c in CANONICAL_COLUMNS},
        "timestamp": {"column": "order_timestamp"},
        "categories": {
            "weather": {v: v for v in ALLOWED["weather"]},
            "traffic_level": {v: v for v in ALLOWED["traffic_level"]},
            "vehicle_type": {v: v for v in ALLOWED["vehicle_type"]},
        },
        "target_cleaner": None,
        "drop_zero_coords": False,
    },
    # The popular Kaggle "Food Delivery Time" dataset (Zomato-style, India).
    # CHECK these column names and values against the file you actually chose!
    # NOTE for the lead: this dataset has no "rain" and no "car" values, so
    # those canonical categories simply never appear. That is allowed, but the
    # data team must tell the lead (see the mapping decisions in eda_report.md).
    "kaggle_food_delivery": {
        "columns": {
            "order_id": "ID",
            "pickup_lat": "Restaurant_latitude",
            "pickup_lon": "Restaurant_longitude",
            "dropoff_lat": "Delivery_location_latitude",
            "dropoff_lon": "Delivery_location_longitude",
            "weather": "Weatherconditions",
            "traffic_level": "Road_traffic_density",
            "vehicle_type": "Type_of_vehicle",
            "courier_rating": "Delivery_person_Ratings",
            "delivery_time_minutes": "Time_taken(min)",
        },
        "timestamp": {
            "date": "Order_Date",
            "time": "Time_Orderd",
            "date_format": "%d-%m-%Y",
        },
        "categories": {
            "weather": {
                "conditions sunny": "clear",
                "conditions cloudy": "cloudy",
                "conditions fog": "fog",
                "conditions stormy": "storm",
                "conditions sandstorms": "storm",
                "conditions windy": "cloudy",  # DECISION: no windy in schema
            },
            "traffic_level": {"low": "low", "medium": "medium", "high": "high", "jam": "jam"},
            "vehicle_type": {
                "motorcycle": "bike",
                "bicycle": "bike",
                "scooter": "scooter",
                "electric_scooter": "scooter",
            },
        },
        "target_cleaner": lambda s: pd.to_numeric(
            s.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce"
        ),
        "drop_zero_coords": True,
    },
}


def _strip_text(series: pd.Series) -> pd.Series:
    """Lowercase, trim, and turn 'nan'/empty strings into real NaN."""
    s = series.astype("string").str.strip().str.lower()
    return s.mask(s.isin(["", "nan", "none", "null", "n/a"]))


def _build_timestamp(raw: pd.DataFrame, spec: dict) -> pd.Series:
    """Return a datetime Series from the preset's timestamp spec."""
    if "column" in spec:
        return pd.to_datetime(raw[spec["column"]], errors="coerce")
    date = _strip_text(raw[spec["date"]])
    time = _strip_text(raw[spec["time"]])
    return pd.to_datetime(
        date + " " + time, format=f"{spec['date_format']} %H:%M:%S", errors="coerce"
    )


def clean(raw_path: str, preset: str = "canonical") -> pd.DataFrame:
    """Read ``raw_path`` and return a DataFrame in the canonical schema.

    Steps: map columns -> fix types -> lowercase text -> map categories ->
    drop missing -> drop impossible values -> drop duplicates.
    Prints a short report of how many rows each step removed.
    """
    cfg = PRESETS[preset]
    raw = pd.read_csv(raw_path)
    raw.columns = [c.strip() for c in raw.columns]
    n0 = len(raw)
    print(f"[clean] read {n0} rows from {raw_path} (preset={preset})")

    # Fail loudly (do NOT invent values) if the dataset lacks a mapped column.
    needed = [v for k, v in cfg["columns"].items() if v is not None]
    ts = cfg["timestamp"]
    needed += [ts[k] for k in ("column", "date", "time") if k in ts]
    missing_cols = [c for c in needed if c not in raw.columns]
    if missing_cols:
        raise KeyError(
            f"Raw file is missing columns {missing_cols}. Tell the lead BEFORE "
            "inventing values (see CONTRACT.md section 2)."
        )

    df = pd.DataFrame(index=raw.index)

    # ---- identifier ----
    id_col = cfg["columns"].get("order_id")
    if id_col is None:
        df["order_id"] = [f"ORD{i + 1:06d}" for i in range(len(raw))]
    else:
        df["order_id"] = _strip_text(raw[id_col]).str.upper()

    # ---- timestamp -> "YYYY-MM-DD HH:MM:SS" ----
    df["order_timestamp"] = _build_timestamp(raw, ts)

    # ---- numeric columns ----
    for col in ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "courier_rating"]:
        df[col] = pd.to_numeric(raw[cfg["columns"][col]], errors="coerce")

    # ---- target ----
    target_raw = raw[cfg["columns"][TARGET]]
    if cfg["target_cleaner"] is not None:
        df[TARGET] = cfg["target_cleaner"](target_raw)
    else:
        df[TARGET] = pd.to_numeric(target_raw, errors="coerce")

    # ---- categories: lowercase, then map to contract values ----
    for col, mapping in cfg["categories"].items():
        lowered = _strip_text(raw[cfg["columns"][col]])
        df[col] = lowered.map(mapping)
        unmapped = sorted(set(lowered.dropna()) - set(mapping))
        if unmapped:
            print(f"[clean] WARNING {col}: unmapped values {unmapped} -> rows dropped. "
                  "Add them to the preset (and tell the lead).")

    # ---- missing values: drop (never invent) ----
    df = df.dropna()
    print(f"[clean] after dropping missing/unmapped: {len(df)} rows")

    # ---- impossible values ----
    ok = (
        df["pickup_lat"].between(-90, 90)
        & df["dropoff_lat"].between(-90, 90)
        & df["pickup_lon"].between(-180, 180)
        & df["dropoff_lon"].between(-180, 180)
        & df["courier_rating"].between(*RATING_RANGE)
        & df[TARGET].between(*TIME_RANGE)
    )
    if cfg.get("drop_zero_coords"):
        zero = (
            (df["pickup_lat"] == 0) | (df["pickup_lon"] == 0)
            | (df["dropoff_lat"] == 0) | (df["dropoff_lon"] == 0)
        )
        ok &= ~zero
    df = df[ok]
    print(f"[clean] after removing impossible values: {len(df)} rows")

    # ---- duplicates: same order_id first, then identical rows ----
    df = df.drop_duplicates(subset="order_id", keep="first").drop_duplicates()
    print(f"[clean] after dropping duplicates: {len(df)} rows")

    # ---- final types / formatting ----
    df["order_timestamp"] = pd.to_datetime(df["order_timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "courier_rating", TARGET]:
        df[col] = df[col].astype(float)
    for col in ["order_id", "weather", "traffic_level", "vehicle_type"]:
        df[col] = df[col].astype(str)

    df = df[CANONICAL_COLUMNS].reset_index(drop=True)
    print(f"[clean] kept {len(df)} of {n0} rows ({len(df) / max(n0, 1):.1%})")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean a raw delivery dataset.")
    parser.add_argument("--raw", required=True, help="path to the raw CSV in data/raw/")
    parser.add_argument("--preset", default="canonical", choices=sorted(PRESETS))
    parser.add_argument("--out", default="data/processed/cleaned_data.csv")
    args = parser.parse_args()

    df = clean(args.raw, preset=args.preset)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[clean] wrote {args.out}")


if __name__ == "__main__":
    main()
