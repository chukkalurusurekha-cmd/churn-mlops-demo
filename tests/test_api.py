import os
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

# Make sure data and model exist before testing
if not os.path.exists("models/model.joblib"):
    subprocess.run([sys.executable, "-m", "src.generate_data"], check=True)
    subprocess.run([sys.executable, "-m", "src.train"], check=True)

from src.app import app  # noqa: E402

client = TestClient(app)

GOOD = {"tenure": 3, "monthly_charges": 95.5, "support_calls": 5, "contract_months": 1}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in (0, 1)


def test_risky_customer_scores_higher_than_loyal_customer():
    risky = client.post("/predict", json=GOOD).json()["churn_probability"]
    loyal = client.post(
        "/predict",
        json={"tenure": 60, "monthly_charges": 40, "support_calls": 0, "contract_months": 24},
    ).json()["churn_probability"]
    assert risky > loyal


@pytest.mark.parametrize("field,value", [("tenure", -5), ("monthly_charges", 9999), ("support_calls", -1)])
def test_invalid_input_rejected(field, value):
    bad = {**GOOD, field: value}
    assert client.post("/predict", json=bad).status_code == 422


def test_missing_field_rejected():
    bad = {k: v for k, v in GOOD.items() if k != "tenure"}
    assert client.post("/predict", json=bad).status_code == 422
