from fastapi.testclient import TestClient

from app.main import app, get_app_name

client = TestClient(app)


def test_get_app_name() -> None:
    assert get_app_name() == "Nabd AI"


def test_health_check() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_echo_valid_message() -> None:
    response = client.post("/echo", json={"message": "Hello, Nabd AI!"})

    assert response.status_code == 200
    assert response.json() == {"reply": "You said: Hello, Nabd AI!"}


def test_echo_empty_message_returns_unprocessable_entity() -> None:
    response = client.post("/echo", json={"message": ""})

    assert response.status_code == 422


def test_echo_missing_message_returns_unprocessable_entity() -> None:
    response = client.post("/echo", json={})

    assert response.status_code == 422


def test_echo_numeric_message_returns_unprocessable_entity() -> None:
    response = client.post("/echo", json={"message": 123})

    assert response.status_code == 422


def test_echo_overlong_message_returns_unprocessable_entity() -> None:
    response = client.post("/echo", json={"message": "a" * 501})

    assert response.status_code == 422


def test_unknown_route_returns_not_found() -> None:
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}
