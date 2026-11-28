"""deploy/dummy_model.py -- builds a TEMPORARY model so deploy can work before
modeling/best_model.joblib exists.

It uses features.pipeline.build_pipeline() + Ridge, trained on data/sample_data.csv,
and saves deploy/dummy_model.joblib. Same interface as the real model:
a DataFrame of the 9 input columns in, minutes out.

Run from the repo root:
    python deploy/dummy_model.py
"""
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from features.pipeline import INPUT_COLUMNS, build_pipeline  # noqa: E402

SAMPLE_PATH = REPO_ROOT / "data" / "sample_data.csv"
DUMMY_PATH = REPO_ROOT / "deploy" / "dummy_model.joblib"
TARGET = "delivery_time_minutes"


def build_and_save(path: Path = DUMMY_PATH) -> Path:
    """Train the dummy Ridge pipeline on sample_data.csv and save it."""
    df = pd.read_csv(SAMPLE_PATH)
    X, y = df[INPUT_COLUMNS], df[TARGET]
    model = Pipeline([("prep", build_pipeline()), ("model", Ridge(random_state=42))])
    model.fit(X, y)
    joblib.dump(model, path)
    return path


if __name__ == "__main__":
    out = build_and_save()
    print(f"Saved dummy model to {os.path.relpath(out, REPO_ROOT)}")
