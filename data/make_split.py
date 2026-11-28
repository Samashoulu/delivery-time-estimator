"""data/make_split.py -- the ONE official 80/20 train/test split.

CONTRACT.md section 3: made ONCE by the data team in Week 1 with
    train_test_split(test_size=0.2, random_state=42, shuffle=True)
and never regenerated afterwards. To protect that, this script refuses to
overwrite existing train.csv / test.csv unless you pass --force
(only do that with the lead's permission).

Run from the repo root:
    python data/make_split.py
"""
import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split


def make_split(cleaned_path: str, out_dir: str, force: bool = False) -> None:
    """Split ``cleaned_path`` 80/20 and write train.csv and test.csv to ``out_dir``."""
    train_path = os.path.join(out_dir, "train.csv")
    test_path = os.path.join(out_dir, "test.csv")
    if not force and (os.path.exists(train_path) or os.path.exists(test_path)):
        raise FileExistsError(
            "train.csv / test.csv already exist. The split must be made ONCE and never "
            "regenerated (CONTRACT.md section 3). Ask the lead before using --force."
        )

    df = pd.read_csv(cleaned_path)
    train, test = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)

    os.makedirs(out_dir, exist_ok=True)
    train.to_csv(train_path, index=False)  # same columns as cleaned_data.csv
    test.to_csv(test_path, index=False)
    print(f"[split] {len(df)} rows -> train {len(train)} / test {len(test)}")
    print(f"[split] wrote {train_path} and {test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the fixed train/test split.")
    parser.add_argument("--cleaned", default="data/processed/cleaned_data.csv")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--force", action="store_true", help="overwrite existing split (lead only)")
    args = parser.parse_args()
    make_split(args.cleaned, args.out_dir, force=args.force)
