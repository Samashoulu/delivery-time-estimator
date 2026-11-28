"""modeling/train.py -- train, tune, compare and save the delivery-time models.

CONTRACT.md section 5. Run from the REPO ROOT (needed so that
`features.pipeline` is importable when the model is unpickled):

    python modeling/train.py
    python modeling/train.py --train data/processed/train.csv --test data/processed/test.csv
    python modeling/train.py --train data/sample_data.csv --test data/sample_data.csv --fast   # smoke test

Rules enforced here
  * every model = Pipeline([("prep", build_pipeline()), ("model", estimator)])
  * fitting and tuning use train.csv ONLY (cross-validation on train)
  * test.csv is used once, for the final scores
  * the model with the lowest test MAE is saved as modeling/best_model.joblib
  * seed 42 everywhere
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

# Make "from features.pipeline import ..." work when run as a script from repo root.
sys.path.insert(0, os.getcwd())
from features.pipeline import INPUT_COLUMNS, build_pipeline  # noqa: E402

SEED = 42
TARGET = "delivery_time_minutes"
MODEL_NAMES = ["ridge", "random_forest", "xgboost", "lightgbm"]

# Hyper-parameter search ranges (also copied into notes.md for the slides).
# Keys use the "model__" prefix because the estimator is the "model" step.
SEARCH_SPACES = {
    "ridge": {"model__alpha": uniform(0.01, 100.0)},
    "random_forest": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": [None, 8, 12, 16, 24],
        "model__min_samples_leaf": randint(1, 10),
        "model__max_features": ["sqrt", 0.5, 1.0],
    },
    "xgboost": {
        "model__n_estimators": randint(100, 500),
        "model__max_depth": randint(3, 9),
        "model__learning_rate": uniform(0.02, 0.28),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
    "lightgbm": {
        "model__n_estimators": randint(100, 500),
        "model__num_leaves": randint(15, 80),
        "model__learning_rate": uniform(0.02, 0.28),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
}


def load_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read a CSV; return (X with the 9 input columns, y = target).

    order_id and the target are dropped from X.
    """
    df = pd.read_csv(path)
    y = df[TARGET].astype(float)
    X = df.drop(columns=[c for c in ["order_id", TARGET] if c in df.columns])
    return X[INPUT_COLUMNS], y


def build_models() -> dict:
    """Return {name: untrained Pipeline([("prep", ...), ("model", estimator)])}.

    xgboost / lightgbm are imported here so that a missing library gives a clear
    message instead of breaking the import of this whole module.
    """
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    estimators = {
        "ridge": Ridge(random_state=SEED),
        "random_forest": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "xgboost": XGBRegressor(random_state=SEED, n_jobs=-1, objective="reg:squarederror"),
        "lightgbm": LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
    }
    return {
        name: Pipeline([("prep", build_pipeline()), ("model", est)])
        for name, est in estimators.items()
    }


def tune(name: str, pipeline: Pipeline, X: pd.DataFrame, y: pd.Series,
         n_iter: int = 20, cv: int = 5) -> Pipeline:
    """Tune with RandomizedSearchCV (cross-validation on TRAIN only).

    Scoring = negative MAE (our primary metric). Returns the best pipeline,
    refit on all of the training data.
    """
    n_iter = max(1, n_iter)
    cv = max(2, min(cv, len(X)))  # tiny files (smoke tests) cannot do 5 folds
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=SEARCH_SPACES[name],
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=SEED,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    print(f"  [{name}] best CV MAE = {-search.best_score_:.3f}  params = {search.best_params_}")
    return search.best_estimator_


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Return {"mae": ..., "rmse": ...} (minutes) for a fitted pipeline."""
    pred = pipeline.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
    }


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Train and compare delivery-time models.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--n-iter", type=int, default=20, help="random-search iterations per model")
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds (train only)")
    parser.add_argument("--fast", action="store_true", help="tiny search, for smoke tests")
    parser.add_argument("--out-dir", default="modeling", help="where to write outputs")
    args = parser.parse_args(argv)
    if args.fast:
        args.n_iter, args.cv = 2, 2

    X_train, y_train = load_data(args.train)
    X_test, y_test = load_data(args.test)
    print(f"train: {len(X_train)} rows | test: {len(X_test)} rows")

    models = build_models()
    results, fitted = {}, {}
    for name in MODEL_NAMES:
        t0 = time.time()
        print(f"Training {name} ...")
        # Tuning/fitting sees TRAIN ONLY.
        fitted[name] = tune(name, models[name], X_train, y_train, args.n_iter, args.cv)
        # Test set is touched once, here, for the final scores.
        results[name] = evaluate(fitted[name], X_test, y_test)
        print(f"  [{name}] test MAE = {results[name]['mae']:.3f}  RMSE = {results[name]['rmse']:.3f}"
              f"  ({time.time() - t0:.0f}s)")

    best = min(results, key=lambda n: results[n]["mae"])  # lowest test MAE
    metrics = {
        "metric_for_selection": "mae",
        "best_model": best,
        "models": {n: {"mae": round(r["mae"], 4), "rmse": round(r["rmse"], 4)}
                   for n, r in results.items()},
    }

    os.makedirs(args.out_dir, exist_ok=True)
    joblib.dump(fitted[best], os.path.join(args.out_dir, "best_model.joblib"))
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    ridge_mae = results["ridge"]["mae"]
    print(f"\nBest model: {best} (MAE {results[best]['mae']:.3f})")
    if best != "ridge" and results[best]["mae"] < ridge_mae:
        print(f"Beats the Ridge baseline by {ridge_mae - results[best]['mae']:.3f} minutes MAE.")
    else:
        print("WARNING: the best model does not beat Ridge on MAE -- tell the lead.")
    print(f"Saved {args.out_dir}/best_model.joblib and {args.out_dir}/metrics.json")
    return metrics


if __name__ == "__main__":
    main()
