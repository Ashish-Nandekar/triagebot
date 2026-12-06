"""Pydantic schemas for request/response validation."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    environment: str


class RootResponse(BaseModel):
    """Root endpoint response."""

    service: str
    version: str
    status: str
