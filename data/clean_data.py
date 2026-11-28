<<<<<<< HEAD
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
=======
"""Data team: clean the raw Amazon delivery dataset into the CONTRACT.md schema.

Run from the repo root (the folder that contains README.md):

    python data/clean_data.py
    python data/clean_data.py --raw data/raw/amazon_delivery.csv

Produces:
    data/processed/cleaned_data.csv
    data/processed/train.csv
    data/processed/test.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42  # CONTRACT: random seed everywhere is 42
RAW_DEFAULT = "data/raw/amazon_delivery.csv"
OUT_DIR = "data/processed"

# ---------------------------------------------------------------------------
# DECISIONS TO CONFIRM WITH THE LEAD (write the final answer in data/README.md)
# The contract only allows these values, so the raw categories must be mapped.
# Any raw value NOT in a map below is dropped (and the count is printed).
# ---------------------------------------------------------------------------
WEATHER_MAP = {
    "sunny": "clear",
    "windy": "clear",       # DECISION: windy -> clear
    "cloudy": "cloudy",
    "fog": "fog",
    "stormy": "storm",
    "sandstorms": "storm",  # DECISION: sandstorms -> storm
    # NOTE: the raw data has no "rain", so "rain" will have zero rows.
}
TRAFFIC_MAP = {"low": "low", "medium": "medium", "high": "high", "jam": "jam"}
VEHICLE_MAP = {
    "motorcycle": "bike",   # DECISION: motorcycle -> bike
    "bicycle": "bike",
    "scooter": "scooter",
    "van": "car",           # DECISION: van -> car
}

# Rows outside these limits are removed (CONTRACT rules + one sanity filter).
MIN_MINUTES, MAX_MINUTES = 5, 180
MAX_DISTANCE_KM = 100  # DECISION: drop rows with impossible pickup->dropoff distance

RENAME = {
    "Order_ID": "order_id",
    "Store_Latitude": "pickup_lat",
    "Store_Longitude": "pickup_lon",
    "Drop_Latitude": "dropoff_lat",
    "Drop_Longitude": "dropoff_lon",
    "Weather": "weather",
    "Traffic": "traffic_level",
    "Vehicle": "vehicle_type",
    "Agent_Rating": "courier_rating",
    "Delivery_Time": "delivery_time_minutes",
}

# CONTRACT section 2: exact column order
FINAL_COLUMNS = [
    "order_id", "order_timestamp", "pickup_lat", "pickup_lon",
    "dropoff_lat", "dropoff_lon", "weather", "traffic_level",
    "vehicle_type", "courier_rating", "delivery_time_minutes",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between two points (Earth radius 6371, as in the contract)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def log_drop(step, before, after):
    print(f"  {step:<45} dropped {before - after:>6}  (left: {after})")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    print(f"Raw rows: {len(raw)}")
    df = raw.copy()

    # 1. Build order_timestamp from Order_Date + Order_Time
    ts = pd.to_datetime(
        df["Order_Date"].astype(str).str.strip() + " " + df["Order_Time"].astype(str).str.strip(),
        errors="coerce",
    )
    df["order_timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    n = len(df)
    df = df[ts.notna()]
    log_drop("missing/unparseable order date or time", n, len(df))

    # 2. Rename to contract names, keep only what we need
    df = df.rename(columns=RENAME)
    df = df[[c for c in FINAL_COLUMNS if c in df.columns]].copy()

    # 3. Text columns: strip spaces, lowercase, then map to allowed contract values
    for col, mapping in [("weather", WEATHER_MAP),
                         ("traffic_level", TRAFFIC_MAP),
                         ("vehicle_type", VEHICLE_MAP)]:
        cleaned = df[col].astype(str).str.strip().str.lower()
        mapped = cleaned.map(mapping)
        unmapped = sorted(set(cleaned[mapped.isna()]))
        if unmapped:
            print(f"  {col}: values not in map (rows dropped): {unmapped}")
        df[col] = mapped
        n = len(df)
        df = df[df[col].notna()]
        log_drop(f"unmapped {col}", n, len(df))

    # 4. Numeric columns
    num_cols = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
                "courier_rating", "delivery_time_minutes"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    n = len(df)
    df = df.dropna(subset=num_cols)
    log_drop("missing numeric values (rating, coords, time)", n, len(df))

    # 5. Coordinates: zeros and out-of-range values are bad data
    coords = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon"]
    n = len(df)
    df = df[(df[coords] != 0).all(axis=1)]
    log_drop("zero coordinates", n, len(df))
    n = len(df)
    df = df[df["pickup_lat"].between(-90, 90) & df["dropoff_lat"].between(-90, 90)
            & df["pickup_lon"].between(-180, 180) & df["dropoff_lon"].between(-180, 180)]
    log_drop("coordinates out of range", n, len(df))

    # 6. Impossible distances
    dist = haversine_km(df["pickup_lat"], df["pickup_lon"], df["dropoff_lat"], df["dropoff_lon"])
    n = len(df)
    df = df[dist <= MAX_DISTANCE_KM]
    log_drop(f"distance over {MAX_DISTANCE_KM} km", n, len(df))

    # 7. Contract ranges
    n = len(df)
    df = df[df["courier_rating"].between(1.0, 5.0)]
    log_drop("courier_rating outside 1-5", n, len(df))
    n = len(df)
    df = df[df["delivery_time_minutes"].between(MIN_MINUTES, MAX_MINUTES)]
    log_drop(f"delivery time outside {MIN_MINUTES}-{MAX_MINUTES} min", n, len(df))

    # 8. Duplicate orders
    n = len(df)
    df = df.drop_duplicates(subset="order_id")
    log_drop("duplicate order_id", n, len(df))

    df["order_id"] = df["order_id"].astype(str)
    df = df[FINAL_COLUMNS].reset_index(drop=True)
    print(f"Clean rows: {len(df)}")
    return df


def validate(df: pd.DataFrame, name: str) -> None:
    """Check every CONTRACT rule. Raises AssertionError if something is wrong."""
    assert list(df.columns) == FINAL_COLUMNS, f"{name}: wrong columns {list(df.columns)}"
    assert df.isna().sum().sum() == 0, f"{name}: has missing values"
    assert df["order_id"].is_unique, f"{name}: order_id not unique"
    pd.to_datetime(df["order_timestamp"], format="%Y-%m-%d %H:%M:%S")  # raises if bad format
    assert df["pickup_lat"].between(-90, 90).all() and df["dropoff_lat"].between(-90, 90).all()
    assert df["pickup_lon"].between(-180, 180).all() and df["dropoff_lon"].between(-180, 180).all()
    assert df["weather"].isin(["clear", "cloudy", "rain", "fog", "storm"]).all()
    assert df["traffic_level"].isin(["low", "medium", "high", "jam"]).all()
    assert df["vehicle_type"].isin(["bike", "scooter", "car"]).all()
    assert df["courier_rating"].between(1.0, 5.0).all()
    assert df["delivery_time_minutes"].between(5, 180).all()
    for col in ["weather", "traffic_level", "vehicle_type"]:
        assert (df[col] == df[col].str.lower()).all(), f"{name}: {col} not lowercase"
    print(f"  OK  {name}: {df.shape[0]} rows, {df.shape[1]} columns")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=RAW_DEFAULT, help="path to the raw Kaggle CSV")
    args = parser.parse_args()

    if not os.path.exists(args.raw):
        raise SystemExit(f"Raw file not found: {args.raw}\n"
                         "Download amazon_delivery.csv from Kaggle and put it there.")

    raw = pd.read_csv(args.raw)
    df = clean(raw)

    # CONTRACT: 80/20 split, made ONCE
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(f"{OUT_DIR}/cleaned_data.csv", index=False)
    train.to_csv(f"{OUT_DIR}/train.csv", index=False)
    test.to_csv(f"{OUT_DIR}/test.csv", index=False)

    print("\nValidating against CONTRACT.md:")
    for name in ["cleaned_data", "train", "test"]:
        validate(pd.read_csv(f"{OUT_DIR}/{name}.csv", keep_default_na=False), name)

    sample = "data/sample_data.csv"
    if os.path.exists(sample):
        same = list(pd.read_csv(sample, nrows=1).columns) == FINAL_COLUMNS
        print(f"  Columns match data/sample_data.csv: {same}")

    print("\nCategory counts (put these in your EDA report):")
    for col in ["weather", "traffic_level", "vehicle_type"]:
        print(df[col].value_counts().to_string(), "\n")
>>>>>>> 75dff135d6ee8af0ea1718ab94e6b4654384e430


if __name__ == "__main__":
    main()
