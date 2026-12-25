from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"message": "ok"}


def test_predict_valid():
    payload = {
        "Time": 100.0,
        "Features": [0.0] * 28,
        "Amount": 150.0
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()
    assert result["prediction"] in [0, 1]

    if result["prediction"] == 0:
        assert result["message"] == "the transaction is normal"
    else:
        assert result["message"] == "suspected fraud"

def test_predict_invalid_features():
    payload = {
        "Time": 100.0,
        "Features": [0.0] * 27,
        "Amount": 150.0
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    
def test_predict_missing_field():
    payload = {
        "Time": 100.0,
        "Features": [0.0] * 28
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422