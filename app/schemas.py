"""Pydantic models used by the Nabd AI API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EchoRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class EchoResponse(BaseModel):
    reply: str


class DocumentUploadResponse(BaseModel):
    filename: str
    type: Literal["application/pdf", "text/plain"]
    size: int


class ErrorResponse(BaseModel):
    detail: str


class SessionCreateResponse(BaseModel):
    """A bearer capability, not an authenticated user identity."""

    session_token: str


class DocumentCreateResponse(BaseModel):
    document_id: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must contain non-whitespace characters")
        return value
