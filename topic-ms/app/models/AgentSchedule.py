from datetime import datetime
from uuid import UUID, uuid4

from beanie import Document
from pydantic import ConfigDict, Field


class AgentSchedule(Document):
    """Self-scheduling timestamps for the taxonomy agent's three checks.

    Agent MS has no database of its own (by design), so this scheduling state
    lives here. Merge, split, and coverage-gap each schedule themselves
    INDEPENDENTLY, on their own cadence — hence a next/last pair per check
    rather than one shared pair. `next*CheckAt` is when that check is next due;
    `last*CheckAt` is when it last ran (also the window for "articles since the
    last check"). This is NOT an audit log — per-run history is tracked by
    Agent MS itself. This collection is a SINGLETON: it should only ever hold
    one document (see agent-schedule endpoints, which upsert the first/only doc
    rather than inserting a new one per write).
    """

    id: UUID = Field(default_factory=uuid4)
    nextMergeCheckAt: datetime | None = None
    lastMergeCheckAt: datetime | None = None
    nextSplitCheckAt: datetime | None = None
    lastSplitCheckAt: datetime | None = None
    nextCoverageGapCheckAt: datetime | None = None
    lastCoverageGapCheckAt: datetime | None = None
    modifiedAt: datetime = Field(default_factory=lambda: datetime.now())
    model_config = ConfigDict(
        json_encoders={
            UUID: str  # Use the str() function to encode any UUID object
        }
    )

    class Settings:
        name = "agent_schedule"
