"""Pydantic models used by the Nabd AI API."""

from typing import Literal

from pydantic import BaseModel, Field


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
