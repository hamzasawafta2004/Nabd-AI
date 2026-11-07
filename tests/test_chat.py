import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.schemas import ChatRequest

client = TestClient(app)


def test_valid_chat_request_returns_generic_service_unavailable() -> None:
    message = "A private message that must not be echoed"
    response = client.post("/chat", json={"message": message})

    assert response.status_code == 503
    assert response.json() == {"detail": "Chat service is not available yet."}
    assert message not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   \t\n"},
        {},
        {"message": 123},
        {"message": None},
        {"message": "x" * 4001},
    ],
)
def test_invalid_chat_requests_return_sanitized_validation_error(payload) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid chat request."}


def test_rejected_chat_message_is_not_in_validation_response() -> None:
    rejected_message = "PRIVATE_CHAT_TEXT_" + ("x" * 4001)
    response = client.post("/chat", json={"message": rejected_message})

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid chat request."}
    assert rejected_message not in response.text
    assert "PRIVATE_CHAT_TEXT_" not in response.text


def test_chat_request_enforces_character_limit() -> None:
    accepted = ChatRequest(message="a" * 4000)
    assert len(accepted.message) == 4000

    with pytest.raises(ValidationError):
        ChatRequest(message="a" * 4001)


def test_chat_openapi_documents_only_unavailable_and_validation_responses() -> None:
    responses = app.openapi()["paths"]["/chat"]["post"]["responses"]

    assert "200" not in responses
    assert {"422", "503"} <= responses.keys()
    assert (
        responses["422"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ErrorResponse"
    )
    assert (
        responses["503"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/ErrorResponse"
    )


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/echo", {}),
        ("/documents", None),
    ],
)
def test_existing_route_validation_responses_keep_default_shape(path, payload) -> None:
    response = (
        client.post(path, json=payload)
        if payload is not None
        else client.post(path)
    )

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_existing_validation_openapi_schemas_remain_unchanged() -> None:
    paths = app.openapi()["paths"]
    for path in ("/echo", "/documents"):
        response_schema = paths[path]["post"]["responses"]["422"]
        assert (
            response_schema["content"]["application/json"]["schema"]["$ref"]
            == "#/components/schemas/HTTPValidationError"
        )
