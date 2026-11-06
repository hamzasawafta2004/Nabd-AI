import pytest
from fastapi.testclient import TestClient

from app.api.documents import MAX_FILE_SIZE
from app.main import app

client = TestClient(app)


def test_upload_valid_pdf_returns_metadata() -> None:
    content = b"%PDF-1.7\nexample PDF bytes"

    response = client.post(
        "/documents",
        files={"file": ("report.pdf", content, "text/plain")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "filename": "report.pdf",
        "type": "application/pdf",
        "size": len(content),
    }


def test_upload_valid_txt_returns_metadata() -> None:
    content = b"Nabd AI hello"

    response = client.post(
        "/documents",
        files={"file": ("notes.txt", content, "application/octet-stream")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "filename": "notes.txt",
        "type": "text/plain",
        "size": len(content),
    }


@pytest.mark.parametrize(
    ("filename", "content", "expected_filename", "expected_type"),
    [
        ("REPORT.PDF", b"%PDF-1.4\n", "REPORT.PDF", "application/pdf"),
        (r"folder\notes.TXT", b"hello", "notes.TXT", "text/plain"),
        ("folder/notes.txt", b"hello", "notes.txt", "text/plain"),
    ],
)
def test_upload_is_case_insensitive_and_sanitizes_filename(
    filename: str,
    content: bytes,
    expected_filename: str,
    expected_type: str,
) -> None:
    response = client.post("/documents", files={"file": (filename, content)})

    assert response.status_code == 200
    assert response.json() == {
        "filename": expected_filename,
        "type": expected_type,
        "size": len(content),
    }


def test_upload_empty_file_returns_bad_request() -> None:
    response = client.post("/documents", files={"file": ("empty.txt", b"")})

    assert response.status_code == 400


def test_upload_unsupported_extension_returns_unsupported_media_type() -> None:
    response = client.post("/documents", files={"file": ("data.bin", b"data")})

    assert response.status_code == 415


def test_upload_pdf_signature_mismatch_returns_unsupported_media_type() -> None:
    response = client.post(
        "/documents",
        files={"file": ("report.pdf", b"not a PDF")},
    )

    assert response.status_code == 415


@pytest.mark.parametrize("content", [b"\xff", b"valid\x00text"])
def test_upload_invalid_txt_returns_unsupported_media_type(content: bytes) -> None:
    response = client.post("/documents", files={"file": ("notes.txt", content)})

    assert response.status_code == 415


def test_upload_missing_file_returns_unprocessable_entity() -> None:
    response = client.post("/documents")

    assert response.status_code == 422


def test_upload_file_at_size_limit_is_accepted() -> None:
    content = b"a" * MAX_FILE_SIZE

    response = client.post("/documents", files={"file": ("large.txt", content)})

    assert response.status_code == 200
    assert response.json()["size"] == MAX_FILE_SIZE


def test_upload_file_over_size_limit_returns_payload_too_large() -> None:
    content = b"a" * (MAX_FILE_SIZE + 1)

    response = client.post("/documents", files={"file": ("large.txt", content)})

    assert response.status_code == 413


def test_upload_unusable_filename_returns_bad_request() -> None:
    response = client.post(
        "/documents",
        files={"file": ("folder\\", b"data")},
    )

    assert response.status_code == 400


def test_documents_openapi_documents_expected_responses() -> None:
    responses = app.openapi()["paths"]["/documents"]["post"]["responses"]

    assert {"200", "400", "413", "415", "422"} <= responses.keys()
    assert (
        responses["200"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/DocumentUploadResponse"
    )
    for status_code in ("400", "413", "415"):
        assert (
            responses[status_code]["content"]["application/json"]["schema"]["$ref"]
            == "#/components/schemas/ErrorResponse"
        )
    assert (
        responses["422"]["content"]["application/json"]["schema"]["$ref"]
        == "#/components/schemas/HTTPValidationError"
    )
