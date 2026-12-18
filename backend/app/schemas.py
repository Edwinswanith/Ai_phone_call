"""API request/response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExecutionEventOut(BaseModel):
    at: str
    level: str
    message: str


class TestCallRequest(BaseModel):
    to: str = Field(..., description="Recipient number in E.164, e.g. +919876543210", max_length=32)


class TestCallResponse(BaseModel):
    status: str = Field("request_accepted", description="Always 'request_accepted' on success")
    provider: str
    request_id: str = Field(..., description="Provider request ID (Plivo request_uuid)")
    api_id: str | None = None
    provider_message: str | None = None
    to: str = Field(..., description="Masked recipient number")
    greeting: str
    answer_url: str
    note: str
    events: list[ExecutionEventOut]


class ErrorBody(BaseModel):
    code: str
    message: str
    hint: str | None = None
    outcome_uncertain: bool = False
    retry_after_seconds: int | None = None
    events: list[ExecutionEventOut] = []


class ErrorResponse(BaseModel):
    error: ErrorBody
