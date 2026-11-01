from fastapi.testclient import TestClient

from app.main import app, get_app_name

client = TestClient(app)


def test_get_app_name() -> None:
    assert get_app_name() == "Nabd AI"


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
