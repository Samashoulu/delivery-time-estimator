"""pytest for deploy/api.py. Run from the repo root:
    python -m pytest deploy/test_api.py
Works with the dummy model (built automatically if no model file exists).
"""
import pytest
from fastapi.testclient import TestClient

from deploy.api import app

VALID = {
    "order_timestamp": "2024-03-18 14:14:00",
    "pickup_lat": 12.9758,
    "pickup_lon": 77.55398,
    "dropoff_lat": 12.93966,
    "dropoff_lon": 77.57197,
    "weather": "fog",
    "traffic_level": "high",
    "vehicle_type": "bike",
    "courier_rating": 4.6,
}


@pytest.fixture(scope="module")
def client():
    # `with` makes FastAPI run the startup code that loads the model.
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_valid_request_returns_number(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    minutes = r.json()["estimated_minutes"]
    assert isinstance(minutes, float)
    assert minutes == round(minutes, 1)


def test_invalid_weather_rejected(client):
    r = client.post("/predict", json={**VALID, "weather": "sunny"})
    assert r.status_code == 422


def test_invalid_traffic_and_vehicle_rejected(client):
    assert client.post("/predict", json={**VALID, "traffic_level": "extreme"}).status_code == 422
    assert client.post("/predict", json={**VALID, "vehicle_type": "drone"}).status_code == 422


def test_out_of_range_values_rejected(client):
    assert client.post("/predict", json={**VALID, "courier_rating": 7}).status_code == 422
    assert client.post("/predict", json={**VALID, "pickup_lat": 123}).status_code == 422


def test_bad_timestamp_rejected(client):
    assert client.post("/predict", json={**VALID, "order_timestamp": "18/03/2024"}).status_code == 422


def test_missing_field_rejected(client):
    bad = dict(VALID)
    bad.pop("weather")
    assert client.post("/predict", json=bad).status_code == 422
