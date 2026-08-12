from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from beanie import Document
from pydantic import ConfigDict, Field


class Article(Document):
    id: UUID = Field(default_factory=uuid4)
    title: str
    translatedTitle: str
    language: str
    publisherCountry: str
    translatedText: str
    summarizedText: str
    topicId: UUID | None = None
    embedding: list[float] | None = None
    # Classification provenance, stamped by topic-ms's classify pipeline (NOT
    # written by Article MS). Without these, escalation rate (vector_search vs
    # claude_fallback) and eval work are unmeasurable, and the low-confidence
    # endpoint can't find the articles Claude was forced to guess on.
    classifiedBy: Literal["vector_search", "claude_fallback"] | None = None
    confidence: float | None = None  # cosine score; None when Claude decided
    classifiedAt: datetime | None = None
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
        name = "articles"
