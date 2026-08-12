from datetime import datetime
from uuid import UUID, uuid4

from beanie import Document
from pydantic import ConfigDict, Field


class Topic(Document):
    id: UUID = Field(default_factory=uuid4)
    label: str
    description: str
    embedding: list[float] | None = None
    createdAt: datetime = Field(
        default_factory=lambda: datetime.now(),
        alias="createdAt",
    )
    modifiedAt: datetime = Field(
        default_factory=lambda: datetime.now(),
        alias="modifiedAt",
    )
    model_config = ConfigDict(
        json_encoders={
            UUID: str  # Use the str() function to encode any UUID object
        }
    )

    class Settings:
        name = "topics"
