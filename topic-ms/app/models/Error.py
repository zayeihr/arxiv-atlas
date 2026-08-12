from datetime import datetime

from fastapi import status
from pydantic import BaseModel, Field

from app.configs.constants import SGT_TIMEZONE


def _now_sgt() -> str:
    return datetime.now(SGT_TIMEZONE).strftime("%Y-%m-%dT%H:%M:%S.%f%Z")


class ErrorResponse(BaseModel):
    # default_factory so each error instance is stamped when it is raised, not
    # once at class-definition (import) time — otherwise every error the service
    # ever returns carries the same frozen import-time timestamp.
    timestamp: str = Field(default_factory=_now_sgt)
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error: str = "Unknown error"
    message: str = ""
    path: str | None = ""
