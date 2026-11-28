"""pytest for features/pipeline.py. Run from repo root:
    python -m pytest features/test_pipeline.py
"""
import numpy as np
import pandas as pd
import pytest

from features.pipeline import INPUT_COLUMNS, NEW_COLUMNS, add_features, build_pipeline

SAMPLE = "data/sample_data.csv"


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(SAMPLE)


def test_adds_all_8_new_columns(sample_df):
    out = add_features(sample_df)
    for col in NEW_COLUMNS:
        assert col in out.columns
    assert len(NEW_COLUMNS) == 8


def test_no_nans_in_new_columns(sample_df):
    out = add_features(sample_df)
    assert not out[NEW_COLUMNS].isna().any().any()


def test_input_not_modified(sample_df):
    before = sample_df.copy(deep=True)
    add_features(sample_df)
    pd.testing.assert_frame_equal(sample_df, before)


def test_original_columns_kept(sample_df):
    out = add_features(sample_df)
    for col in sample_df.columns:
        assert col in out.columns


def test_works_on_one_row(sample_df):
    out = add_features(sample_df.head(1))
    assert len(out) == 1
    assert not out[NEW_COLUMNS].isna().any().any()


def test_works_without_target_and_order_id(sample_df):
    out = add_features(sample_df[INPUT_COLUMNS])
    assert len(out) == len(sample_df)
    assert "order_id" not in out.columns


def test_feature_values_known_row():
    df = pd.DataFrame(
        {
            "order_timestamp": ["2024-03-23 18:30:00"],  # Saturday, hour 18
            "pickup_lat": [12.0],
            "pickup_lon": [77.0],
            "dropoff_lat": [12.0],
            "dropoff_lon": [77.0],
            "weather": ["clear"],
            "traffic_level": ["jam"],
            "vehicle_type": ["bike"],
            "courier_rating": [4.5],
        }
    )
    out = add_features(df).iloc[0]
    assert out["distance_haversine_km"] == pytest.approx(0.0)
    assert out["hour"] == 18
    assert out["day_of_week"] == 5
    assert out["is_weekend"] == 1
    assert out["is_rush_hour"] == 1
    assert out["traffic_level_num"] == 4


def test_haversine_one_degree_latitude():
    df = pd.DataFrame(
        {
            "order_timestamp": ["2024-03-18 10:00:00"],  # Monday
            "pickup_lat": [0.0],
            "pickup_lon": [0.0],
            "dropoff_lat": [1.0],
            "dropoff_lon": [0.0],
            "weather": ["clear"],
            "traffic_level": ["low"],
            "vehicle_type": ["car"],
            "courier_rating": [4.0],
        }
    )
    out = add_features(df).iloc[0]
    expected = 2 * np.pi * 6371.0 / 360.0  # ~111.19 km
    assert out["distance_haversine_km"] == pytest.approx(expected, rel=1e-6)
    assert out["distance_manhattan_km"] == pytest.approx(111.0, rel=1e-6)
    assert out["is_weekend"] == 0
    assert out["is_rush_hour"] == 0


def test_build_pipeline_is_unfitted_with_right_steps():
    pipe = build_pipeline()
    assert [name for name, _ in pipe.steps] == ["add_features", "encode"]
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    with pytest.raises(NotFittedError):
        check_is_fitted(pipe.named_steps["encode"])


def test_fit_transform_on_sample(sample_df):
    X = sample_df[INPUT_COLUMNS]
    out = build_pipeline().fit_transform(X)
    assert out.shape[0] == len(X)
    assert np.isfinite(out).all()


def test_pipeline_one_row_and_unseen_category(sample_df):
    X = sample_df[INPUT_COLUMNS]
    pipe = build_pipeline().fit(X)
    row = X.head(1).copy()
    row["weather"] = "clear"
    assert pipe.transform(row).shape[0] == 1
    row["vehicle_type"] = "drone"  # unseen -> must not crash
    assert pipe.transform(row).shape[0] == 1


def test_target_and_order_id_ignored_by_pipeline(sample_df):
    pipe = build_pipeline().fit(sample_df)  # full df incl. order_id + target
    out = pipe.transform(sample_df.head(3))
    assert out.shape[0] == 3
