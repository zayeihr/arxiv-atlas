"""Schemas for batch-approving proposals in the background.

Approving one proposal triggers a slow server-side reclassify, so approving a
handful one-at-a-time-and-wait is painful. A batch lets the reviewer submit many
ids at once; agent-ms approves them sequentially in the background and tracks
per-proposal status, which the dashboard polls.

Sequential (not parallel) on purpose: Topic MS's approve does delete-then-
reclassify, and concurrent approvals risk operating on overlapping/just-deleted
topics. One at a time is the safe order.
"""

from typing import Literal

from pydantic import BaseModel

# Lifecycle of the whole batch, and of each proposal within it.
BatchStatus = Literal["running", "completed"]
# "auto_rejected": approval hit a 409 (a source topic was already merged/split
# away by an earlier approval), so the proposal is permanently un-approvable —
# we reject it non-destructively rather than leave it stuck in the queue. This
# is a resolved outcome, not a failure. "failed" is reserved for genuinely
# transient/unexpected errors that are worth retrying.
ItemStatus = Literal[
    "pending", "approving", "approved", "auto_rejected", "failed"
]


class BatchApproveRequest(BaseModel):
    """Submit a set of proposal ids to approve in the background."""

    proposal_ids: list[str]


class BatchItem(BaseModel):
    """Status of one proposal within a batch."""

    proposal_id: str
    status: ItemStatus = "pending"
    # Populated only when status == "failed".
    error: str | None = None


class BatchResult(BaseModel):
    """Full state of one batch, returned on submit and on every poll."""

    batch_id: str
    status: BatchStatus
    started_at: str
    finished_at: str | None = None
    items: list[BatchItem] = []
