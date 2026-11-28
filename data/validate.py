"""data/validate.py -- check CSVs against the canonical schema (CONTRACT.md section 2).

validate(df) returns a list of problem strings; an empty list means OK.

Run from the repo root (checks all 3 files and the split):
    python data/validate.py
    python data/validate.py data/sample_data.csv        # any specific files
"""
import re
import sys

import pandas as pd

COLUMNS = [
    "order_id", "order_timestamp", "pickup_lat", "pickup_lon", "dropoff_lat",
    "dropoff_lon", "weather", "traffic_level", "vehicle_type", "courier_rating",
    "delivery_time_minutes",
]
FLOAT_COLUMNS = [
    "pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
    "courier_rating", "delivery_time_minutes",
]
TEXT_COLUMNS = ["order_id", "order_timestamp", "weather", "traffic_level", "vehicle_type"]
ALLOWED = {
    "weather": {"clear", "cloudy", "rain", "fog", "storm"},
    "traffic_level": {"low", "medium", "high", "jam"},
    "vehicle_type": {"bike", "scooter", "car"},
}
RANGES = {
    "pickup_lat": (-90, 90), "dropoff_lat": (-90, 90),
    "pickup_lon": (-180, 180), "dropoff_lon": (-180, 180),
    "courier_rating": (1.0, 5.0), "delivery_time_minutes": (5, 180),
}
TS_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of schema problems (empty list = OK)."""
    problems: list[str] = []

    # ---- columns ----
    missing = [c for c in COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in COLUMNS]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    if missing:
        return problems  # cannot check the rest safely

    # ---- missing values ----
    for col in COLUMNS:
        n = int(df[col].isna().sum())
        if n:
            problems.append(f"{col}: {n} missing values")

    # ---- dtypes ----
    for col in FLOAT_COLUMNS:
        if not pd.api.types.is_float_dtype(df[col]):
            problems.append(f"{col}: expected float, got {df[col].dtype}")
    for col in TEXT_COLUMNS:
        if not (pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object):
            problems.append(f"{col}: expected str, got {df[col].dtype}")

    # ---- order_id unique ----
    dups = int(df["order_id"].duplicated().sum())
    if dups:
        problems.append(f"order_id: {dups} duplicated ids")

    # ---- timestamp format ----
    ts = df["order_timestamp"].astype(str)
    bad_fmt = int((~ts.str.match(TS_PATTERN)).sum())
    if bad_fmt:
        problems.append(f"order_timestamp: {bad_fmt} values not in 'YYYY-MM-DD HH:MM:SS'")
    elif pd.to_datetime(ts, errors="coerce").isna().any():
        problems.append("order_timestamp: some values are not real dates")

    # ---- categories + lowercase ----
    for col, allowed in ALLOWED.items():
        bad = sorted(set(df[col].dropna().astype(str)) - allowed)
        if bad:
            problems.append(f"{col}: invalid values {bad} (allowed: {sorted(allowed)})")
    for col in TEXT_COLUMNS:
        s = df[col].dropna().astype(str)
        if col != "order_id" and (s != s.str.lower()).any():
            problems.append(f"{col}: contains non-lowercase text")

    # ---- numeric ranges ----
    for col, (lo, hi) in RANGES.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        n_bad = int(((vals < lo) | (vals > hi)).sum())
        if n_bad:
            problems.append(f"{col}: {n_bad} values outside [{lo}, {hi}]")

    return problems


def _check_files(paths: list[str]) -> int:
    """Validate each CSV; return the number of files with problems."""
    failed = 0
    frames = {}
    for path in paths:
        df = pd.read_csv(path)
        frames[path] = df
        problems = validate(df)
        if problems:
            failed += 1
            print(f"[FAIL] {path} ({len(df)} rows)")
            for p in problems:
                print(f"   - {p}")
        else:
            print(f"[ OK ] {path} ({len(df)} rows)")
    return failed


if __name__ == "__main__":
    files = sys.argv[1:] or [
        "data/processed/cleaned_data.csv",
        "data/processed/train.csv",
        "data/processed/test.csv",
    ]
    n_failed = _check_files(files)

    # Extra check when validating the default trio: split sanity.
    if len(sys.argv) == 1 and n_failed == 0:
        c, tr, te = (pd.read_csv(f) for f in files)
        if set(tr["order_id"]) & set(te["order_id"]):
            print("[FAIL] train.csv and test.csv share order_ids")
            n_failed += 1
        if len(tr) + len(te) != len(c):
            print("[FAIL] train + test rows != cleaned_data rows")
            n_failed += 1
        share = len(te) / len(c)
        if abs(share - 0.2) > 0.01:
            print(f"[FAIL] test share is {share:.1%}, expected 20%")
            n_failed += 1

    sys.exit(1 if n_failed else 0)
