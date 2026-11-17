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


class GroundedChatRequest(BaseModel):
    document_id: str = Field(max_length=128)
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def nonblank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must contain non-whitespace characters")
        return value


class GroundedSource(BaseModel):
    rank: int
    page_number: int | None
    start_char: int
    end_char: int


class GroundedChatResponse(BaseModel):
    status: Literal["generated", "insufficient_evidence"]
    answer: str
    sources: list[GroundedSource]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def message_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must contain non-whitespace characters")
        return value
