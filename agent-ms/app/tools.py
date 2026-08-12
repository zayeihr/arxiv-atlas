"""Thin async httpx wrappers over Topic MS.

Agent MS has no database of its own; every fact about the taxonomy is fetched
from Topic MS over HTTP. Each function here maps to exactly one Topic MS
endpoint, unwraps the ``{"data": ...}`` envelope, and returns plain
dicts/lists. Nothing clever — this is a plain REST client.

Auth: DEPLOYMENT_ENV=DEVT means Topic MS requires no auth right now, so these
are plain requests with no headers.
"""

import logging

import httpx

from app.configs.constants import TOPIC_MS_BASE_URL

logger = logging.getLogger(__name__)

# All Topic MS routes live under /v1.
_API_PREFIX = "/v1"

# Default timeout for read/discovery calls. Topic MS aggregations (coherence,
# distribution) can be a little slow, so this is already generous.
_TIMEOUT = httpx.Timeout(30.0)

# Approving a proposal is a heavy write: Topic MS creates the new topic(s),
# deletes the old ones, and RECLASSIFIES every affected article — one Bedrock
# call per article. A split of a large topic can run for minutes, so resolution
# gets its own much longer ceiling. (Read is None => wait as long as it takes to
# finish; connect/write/pool still bounded so we fail fast on an unreachable MS.)
_RESOLVE_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


def _unwrap(response: httpx.Response):
    """Raise on HTTP error, then return the ``data`` field of the envelope."""
    response.raise_for_status()
    return response.json()["data"]


async def get_distribution() -> dict:
    """GET /v1/topics/distribution -> {"<topic_id>": count, ..., "unclassified": count}.

    Empty dict ({}) when there are no articles.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(f"{_API_PREFIX}/topics/distribution")
        return _unwrap(response)


async def get_similar(threshold: float) -> list[dict]:
    """GET /v1/topics/similar?threshold= -> list of pairs, highest similarity first.

    Each item: {"topicA": {"id", "label", "description"},
    "topicB": {"id", "label", "description"}, "similarity": float}.
    Empty list ([]) when nothing clears the threshold — never an error.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(
            f"{_API_PREFIX}/topics/similar", params={"threshold": threshold}
        )
        return _unwrap(response)


async def get_sample_articles(topic_id: str, n: int = 10) -> list[dict]:
    """GET /v1/topics/{topic_id}/sample?n= -> list of articles.

    Each item: {"id", "title", "summarizedText" (<=1500 chars)}.
    Empty list ([]) when the topic has no articles or doesn't exist (no 404).
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(
            f"{_API_PREFIX}/topics/{topic_id}/sample", params={"n": n}
        )
        return _unwrap(response)


async def get_intra_topic_coherence(topic_id: str, sample: int = 50) -> dict:
    """GET /v1/topics/{topic_id}/coherence?sample= -> {"topic_id", "coherence": float|null}.

    ``coherence`` is null when the topic has fewer than 2 embedded articles.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(
            f"{_API_PREFIX}/topics/{topic_id}/coherence", params={"sample": sample}
        )
        return _unwrap(response)


async def get_low_confidence_articles(since: str | None = None) -> list[dict]:
    """GET /v1/articles/low-confidence[?since=] -> list of articles force-fit
    via Claude fallback. Each item: {"id", "title", "summarizedText"
    (<=1500 chars), "topicId"}. Empty list if none — never an error."""
    params = {"since": since} if since else {}
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(
            f"{_API_PREFIX}/articles/low-confidence", params=params
        )
        return _unwrap(response)


async def get_agent_schedule() -> dict:
    """GET /v1/agent-schedule -> the six per-check timestamps (each iso-string | null).

    Merge, split, and coverage-gap each schedule themselves independently, so
    the singleton carries a next/last pair per check::

        {"nextMergeCheckAt", "lastMergeCheckAt",
         "nextSplitCheckAt", "lastSplitCheckAt",
         "nextCoverageGapCheckAt", "lastCoverageGapCheckAt"}

    Every field is null until first set (``next*`` before that check has ever
    been scheduled, ``last*`` before it has ever run). Topic MS owns this
    singleton; agent-ms only reads/writes its own working cadence here.
    Returned as-is — callers unwrap whichever field(s) they need.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(f"{_API_PREFIX}/agent-schedule")
        return _unwrap(response)


# snake_case kwarg -> Topic MS's camelCase body field, for the six schedule
# timestamps. Only kwargs actually passed (non-None) are sent.
_SCHEDULE_FIELD_MAP = {
    "next_merge_check_at": "nextMergeCheckAt",
    "last_merge_check_at": "lastMergeCheckAt",
    "next_split_check_at": "nextSplitCheckAt",
    "last_split_check_at": "lastSplitCheckAt",
    "next_coverage_gap_check_at": "nextCoverageGapCheckAt",
    "last_coverage_gap_check_at": "lastCoverageGapCheckAt",
}


async def set_agent_schedule(
    next_merge_check_at: str | None = None,
    last_merge_check_at: str | None = None,
    next_split_check_at: str | None = None,
    last_split_check_at: str | None = None,
    next_coverage_gap_check_at: str | None = None,
    last_coverage_gap_check_at: str | None = None,
) -> dict:
    """PUT /v1/agent-schedule -> the same six-field shape back.

    Each arg is an ISO-8601 timestamp string for one of the three checks'
    next-due / last-ran timestamps. Topic MS does a PARTIAL upsert — only
    fields present in the body are written — so one check's cadence can be
    advanced without touching the other five. Args left as None are omitted
    from the body entirely.
    """
    args = {
        "next_merge_check_at": next_merge_check_at,
        "last_merge_check_at": last_merge_check_at,
        "next_split_check_at": next_split_check_at,
        "last_split_check_at": last_split_check_at,
        "next_coverage_gap_check_at": next_coverage_gap_check_at,
        "last_coverage_gap_check_at": last_coverage_gap_check_at,
    }
    body = {
        _SCHEDULE_FIELD_MAP[key]: value
        for key, value in args.items()
        if value is not None
    }
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.put(f"{_API_PREFIX}/agent-schedule", json=body)
        return _unwrap(response)


async def create_proposal(
    proposal_type: str,
    topic_ids: list[str],
    proposed_topics: list[dict],
    justification: str,
    article_ids: list[str] | None = None,
) -> dict:
    """POST /v1/proposals -> {"id", "status": "pending"}.

    ``proposal_type`` is "merge", "split", or "new_topic". ``topic_ids`` are the
    EXISTING topics being merged/split (deleted on approve); empty for
    new_topic. ``proposed_topics`` are the NEW topics to create, each
    ``{"label", "description"}`` — exactly one for a merge, one per sub-topic
    for a split, one or more for new_topic. ``justification`` is the
    human-facing reasoning shown to a reviewer, NOT a topic description.

    ``article_ids`` applies to new_topic only: the low-confidence articles that
    triggered the coverage-gap check. Topic MS reclassifies exactly these
    against the newly created topic on approve — the ones that now fit bind to
    it and lose the low-confidence flag; the rest keep it. Omit for merge/split
    (Topic MS derives their article set from ``topic_ids`` server-side).
    id/status/timestamps are server-owned.
    """
    body = {
        "type": proposal_type,
        "topicIds": topic_ids,
        "proposedTopics": proposed_topics,
        "justification": justification,
    }
    if article_ids:
        body["articleIds"] = article_ids
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.post(f"{_API_PREFIX}/proposals", json=body)
        return _unwrap(response)


async def list_proposals(status: str | None = None) -> list[dict]:
    """GET /v1/proposals[?status=] -> list of proposals for review.

    ``status`` filters by "pending" / "approved" / "rejected"; omit for all.
    Each item is a full Proposal (id, type, topicIds, proposedTopics,
    justification, status, timestamps).
    """
    params = {"status": status} if status else {}
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(f"{_API_PREFIX}/proposals", params=params)
        return _unwrap(response)


async def check_merge_history(topic_ids: list[str]) -> list[dict]:
    """GET /v1/proposals?status=rejected&topicIds=a,b -> list of matching proposals.

    Matching is Mongo $all: every id passed must appear in a proposal's
    topicIds (order-insensitive, not exact-match). An empty list means the pair
    was NEVER rejected — that empty result IS the memory check, not an error.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.get(
            f"{_API_PREFIX}/proposals",
            params={"status": "rejected", "topicIds": ",".join(topic_ids)},
        )
        return _unwrap(response)


async def approve_proposal(proposal_id: str) -> dict:
    """POST /v1/proposals/{id}/approve -> {"id", "status": "approved"}.

    404 if there is no pending proposal with that id (not found OR already
    resolved — the two cases are indistinguishable). Approving executes the
    merge/split server-side; agent-ms does not implement that logic. Uses the
    long resolution timeout — the reclassification can run for minutes.
    """
    async with httpx.AsyncClient(
        base_url=TOPIC_MS_BASE_URL, timeout=_RESOLVE_TIMEOUT
    ) as client:
        response = await client.post(f"{_API_PREFIX}/proposals/{proposal_id}/approve")
        return _unwrap(response)


async def reject_proposal(proposal_id: str) -> dict:
    """POST /v1/proposals/{id}/reject -> {"id", "status": "rejected"}.

    Same one-shot 404 rule as approve. Rejected proposals are never deleted,
    which is what makes check_merge_history a durable memory.
    """
    async with httpx.AsyncClient(base_url=TOPIC_MS_BASE_URL, timeout=_TIMEOUT) as client:
        response = await client.post(f"{_API_PREFIX}/proposals/{proposal_id}/reject")
        return _unwrap(response)
