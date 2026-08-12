from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from beanie import Document
from pydantic import BaseModel, ConfigDict, Field


class ProposedTopic(BaseModel):
    """A new topic the agent wants to create from a merge/split.

    Carries its own generated description so it can be embedded properly on
    approve, instead of the endpoint reusing the proposal's justification as a
    stand-in description for every new topic.
    """

    label: str
    description: str


class SourceTopic(BaseModel):
    """A snapshot of an existing topic named in `topicIds`, taken at proposal
    creation time.

    Server-populated (clients never send it). Frozen here because approve
    DELETES the source topics, so a live lookup would fail for resolved
    proposals — the reviewer needs the label/description that existed when the
    proposal was made.
    """

    id: UUID
    label: str
    description: str


class Proposal(Document):
    id: UUID = Field(default_factory=uuid4)
    type: Literal["merge", "split", "new_topic"]
    topicIds: list[UUID]
    # For new_topic (coverage-gap) proposals: the low-confidence articles the
    # agent clustered as evidence the taxonomy is missing this topic. On approve
    # these are reclassified against the new topic so the ones that now fit bind
    # to it and lose the claude_fallback flag (those that still don't fit keep
    # it). Empty for merge/split, whose article set is derived from topicIds.
    articleIds: list[UUID] = []
    proposedTopics: list[ProposedTopic]
    justification: str
    # Snapshot of the topicIds' labels/descriptions at creation. Defaults empty
    # so proposals written before this field existed still validate on read.
    sourceTopics: list[SourceTopic] = []
    status: Literal["pending", "approved", "rejected"] = "pending"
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
        name = "proposals"
