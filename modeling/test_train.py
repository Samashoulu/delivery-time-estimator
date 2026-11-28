"""pytest for modeling/train.py. Run from the repo root:
    python -m pytest modeling/test_train.py
Uses data/sample_data.csv for both train and test (code check only) and a fast search.
"""
import json
import os

import joblib
import pandas as pd
import pytest

from features.pipeline import INPUT_COLUMNS
from modeling.train import MODEL_NAMES, evaluate, load_data, main

SAMPLE = "data/sample_data.csv"


@pytest.fixture(scope="module")
def run_outputs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("model_out")
    metrics = main(["--train", SAMPLE, "--test", SAMPLE, "--fast", "--out-dir", str(out_dir)])
    return out_dir, metrics


def test_load_data_drops_id_and_target():
    X, y = load_data(SAMPLE)
    assert list(X.columns) == INPUT_COLUMNS
    assert "order_id" not in X.columns and "delivery_time_minutes" not in X.columns
    assert len(X) == len(y)


def test_output_files_exist(run_outputs):
    out_dir, _ = run_outputs
    assert os.path.exists(out_dir / "best_model.joblib")
    assert os.path.exists(out_dir / "metrics.json")


def test_metrics_json_has_all_models(run_outputs):
    out_dir, _ = run_outputs
    with open(out_dir / "metrics.json") as f:
        m = json.load(f)
    assert m["metric_for_selection"] == "mae"
    assert m["best_model"] in MODEL_NAMES
    assert set(m["models"]) == set(MODEL_NAMES)
    for name in MODEL_NAMES:
        assert "mae" in m["models"][name] and "rmse" in m["models"][name]
    best = m["best_model"]
    assert m["models"][best]["mae"] == min(v["mae"] for v in m["models"].values())


def test_best_model_predicts_one_row(run_outputs):
    out_dir, _ = run_outputs
    model = joblib.load(out_dir / "best_model.joblib")
    row = pd.read_csv(SAMPLE)[INPUT_COLUMNS].head(1)
    pred = model.predict(row)
    assert len(pred) == 1
    assert 0 < float(pred[0]) < 500


def test_evaluate_returns_mae_and_rmse(run_outputs):
    out_dir, _ = run_outputs
    model = joblib.load(out_dir / "best_model.joblib")
    X, y = load_data(SAMPLE)
    scores = evaluate(model, X, y)
    assert set(scores) == {"mae", "rmse"}
    assert scores["rmse"] >= scores["mae"] >= 0
