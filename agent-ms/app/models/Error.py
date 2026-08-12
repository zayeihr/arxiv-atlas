from datetime import datetime

from fastapi import status
from pydantic import BaseModel

from app.configs.constants import SGT_TIMEZONE


class ErrorResponse(BaseModel):
    timestamp: str = datetime.now(SGT_TIMEZONE).strftime("%Y-%m-%dT%H:%M:%S.%f%Z")
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error: str = "Unknown error"
    message: str = ""
    path: str | None = ""
