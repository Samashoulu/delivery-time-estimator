"""features/save_preprocessor.py

Fits build_pipeline() on the INPUT columns of train.csv and saves
features/preprocessor.joblib  (CONTRACT.md section 4).

Run from the repo root:
    python features/save_preprocessor.py
    python features/save_preprocessor.py --train data/sample_data.csv   # early testing
"""
import argparse
import os
import sys

import joblib
import pandas as pd

# Make "from features.pipeline import ..." work when run as a script from repo root.
sys.path.insert(0, os.getcwd())
from features.pipeline import INPUT_COLUMNS, build_pipeline  # noqa: E402

TARGET = "delivery_time_minutes"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and save the preprocessor.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--out", default="features/preprocessor.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    # Drop order_id and target; keep ONLY the 9 input columns. Fit on train only.
    X = df[INPUT_COLUMNS]

    pipe = build_pipeline()
    pipe.fit(X)
    joblib.dump(pipe, args.out)

    n_features = pipe.transform(X.head(1)).shape[1]
    print(f"Fitted on {len(X)} rows -> {n_features} output features")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
