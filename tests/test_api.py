from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.status_code == 404
    

def test_health():
    with patch("app.main.get_model"):
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "UP"


def test_prediction():
    with patch("app.main.get_model") as model:
        model.return_value.predict.return_value = [0]

        response = client.post(
            "/predict",
            json={
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
        )

    assert response.status_code == 200
    assert response.json()["prediction"] == 0


def test_invalid_data():
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_metrics():
    response = client.get("/metrics")

    assert response.status_code == 200
