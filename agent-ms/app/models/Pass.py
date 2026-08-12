"""Request/response schemas for triggering a taxonomy-maintenance pass.

A "pass" is one full run of the orchestrator graph. Because a pass makes many
sequential Bedrock calls and can take tens of seconds, the trigger endpoint
starts it in the background and returns a ``run_id`` immediately; the caller
polls a status endpoint with that id to retrieve the result.
"""

from typing import Literal

from pydantic import BaseModel

from app.state import CandidateResult

# Lifecycle of one background pass.
RunStatus = Literal["running", "completed", "failed"]


class TriggerPassResponse(BaseModel):
    """Returned by POST /v1/passes — the run started, poll with this id."""

    run_id: str
    status: RunStatus


class PassResult(BaseModel):
    """Full state of one pass, returned by GET /v1/passes/{run_id}."""

    run_id: str
    status: RunStatus
    # ISO-8601 UTC timestamps.
    started_at: str
    finished_at: str | None = None
    # Human-readable report (the same text run.py prints); None until complete.
    summary: str | None = None
    # The structured per-candidate outcomes; empty until complete.
    results: list[CandidateResult] = []
    # Populated only when status == "failed".
    error: str | None = None
