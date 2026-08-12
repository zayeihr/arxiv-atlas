import logging
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel

from app.models.AgentSchedule import AgentSchedule
from app.models.Api import ApiResponse
from app.services.taxonomy_service import get_low_confidence_articles

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/articles/low-confidence")
async def low_confidence_articles_endpoint(
    since: datetime | None = None,
) -> ApiResponse[list[dict]]:
    """Articles the classifier force-fit via the Claude fallback.

    A claude_fallback article is one $vectorSearch wasn't confident about, so
    Claude picked the nearest existing topic even when nothing really fit. This
    feeds an agent that checks whether a cluster of these represents a topic the
    taxonomy is missing. Read-only, no PROTECTED — same trust level as the other
    taxonomy-read endpoints (/topics/distribution etc).

    Pass ?since=<ISO datetime> to scope to fallbacks classified at/after then;
    omit for all. In steady state callers should pass `since` — the service
    logs a warning past 500 rows rather than enforcing a hard cap.
    """
    return ApiResponse(data=await get_low_confidence_articles(since))


# The six schedule fields, one next/last pair per independent check. Listed
# once and used to drive the response and the partial update, so adding a
# fourth cadence later is a one-line change here.
_SCHEDULE_FIELDS = (
    "nextMergeCheckAt",
    "lastMergeCheckAt",
    "nextSplitCheckAt",
    "lastSplitCheckAt",
    "nextCoverageGapCheckAt",
    "lastCoverageGapCheckAt",
)


class AgentScheduleBody(BaseModel):
    nextMergeCheckAt: datetime | None = None
    lastMergeCheckAt: datetime | None = None
    nextSplitCheckAt: datetime | None = None
    lastSplitCheckAt: datetime | None = None
    nextCoverageGapCheckAt: datetime | None = None
    lastCoverageGapCheckAt: datetime | None = None


def _schedule_response(schedule: AgentSchedule | None) -> ApiResponse[dict]:
    """Serialize the singleton's timestamps (isoformat or null) uniformly."""
    data: dict = {}
    for field in _SCHEDULE_FIELDS:
        value = getattr(schedule, field) if schedule else None
        data[field] = value.isoformat() if value else None
    return ApiResponse(data=data)


@router.get("/agent-schedule")
async def get_agent_schedule_endpoint() -> ApiResponse[dict]:
    """Return the next/last timestamps for each of the three independent checks.

    Merge, split, and coverage-gap each schedule themselves separately, so this
    returns a next/last pair per check. The agent_schedule collection is a
    singleton — read the first/only doc. A heartbeat script polls this to decide
    which checks are due (next*CheckAt) and to window "articles since the last
    check" (last*CheckAt), so it's an unauthenticated cheap read (no PROTECTED).
    Every field is null until first set.
    """
    return _schedule_response(await AgentSchedule.find_one({}))


@router.put("/agent-schedule")
async def put_agent_schedule_endpoint(
    body: AgentScheduleBody,
) -> ApiResponse[dict]:
    """Partially upsert the singleton schedule's six per-check timestamps.

    PARTIAL update: only fields actually provided (non-null) in the body are
    written, so a caller advancing just one check's cadence (e.g.
    nextMergeCheckAt) never touches the other five. Updates the one existing doc
    in place rather than inserting a new one, so the collection never grows past
    a single row. No PROTECTED — same trust level as proposal creation (Agent MS
    is a trusted internal caller writing its own working state).
    """
    schedule = await AgentSchedule.find_one({})
    if schedule is None:
        schedule = AgentSchedule()
    for field in _SCHEDULE_FIELDS:
        value = getattr(body, field)
        if value is not None:
            setattr(schedule, field, value)
    schedule.modifiedAt = datetime.now()
    await schedule.save()

    return _schedule_response(schedule)
