"""Approve many proposals in the background, tracking per-proposal status.

Mirrors pass_service: an in-memory registry keyed by ``batch_id`` plus a
fire-and-forget asyncio task. The task approves the submitted ids ONE AT A TIME
(see app.models.Batch for why sequential), marking each pending -> approving ->
approved/failed as it goes. A failed proposal does not stop the batch; the rest
still run, and the failure is retained so the reviewer can retry it.

The registry is process-local and NOT durable (lost on restart) — acceptable
for a manually-driven review action.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone

import httpx
from fastapi import HTTPException, status

from app.models.Batch import BatchItem, BatchResult
from app.services.proposal_service import approve, reject

logger = logging.getLogger(__name__)

# batch_id -> BatchResult. Process-local; see module docstring.
_batches: dict[str, BatchResult] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _auto_reject_stale(batch_id: str, item: BatchItem) -> None:
    """Reject a proposal whose approval 409'd (a source topic is already gone).

    Marks the item ``auto_rejected`` (a resolved outcome, not a failure) so it
    drops out of the pending queue cleanly. If the reject call itself fails, we
    fall back to ``failed`` — but a failed reject doesn't stop the batch.
    """
    try:
        await reject(item.proposal_id)
        item.status = "auto_rejected"
        item.error = (
            "A source topic was already merged/split away, so this proposal "
            "could no longer be approved; it was rejected automatically."
        )
        logger.info(
            "Batch %s: auto-rejected stale %s (409 on approve)",
            batch_id,
            item.proposal_id,
        )
    except Exception as exc:  # noqa: BLE001 - a failed reject must not kill the batch
        item.status = "failed"
        item.error = f"stale (409) and reject failed: {type(exc).__name__}: {exc}"
        logger.exception(
            "Batch %s: stale %s but auto-reject failed", batch_id, item.proposal_id
        )


async def _execute_batch(batch_id: str) -> None:
    """Approve each proposal in the batch sequentially, updating item status."""
    record = _batches[batch_id]
    logger.info("Starting approval batch %s (%d proposals)", batch_id, len(record.items))
    for item in record.items:
        item.status = "approving"
        try:
            await approve(item.proposal_id)
            item.status = "approved"
            logger.info("Batch %s: approved %s", batch_id, item.proposal_id)
        except httpx.HTTPStatusError as exc:
            # A 409 means a source topic was already merged/split away by an
            # earlier approval (Topic MS's stale-input guard) — this proposal
            # can NEVER be approved, so auto-reject it rather than leave it
            # stuck as a scary "failed" in the queue. Reject is non-destructive
            # (taxonomy untouched) and feeds the agent's check_merge_history so
            # it stops re-proposing the same stale merge. Any OTHER status code
            # is a genuine/transient error — leave it "failed" and retryable.
            if exc.response.status_code == status.HTTP_409_CONFLICT:
                await _auto_reject_stale(batch_id, item)
            else:
                item.status = "failed"
                item.error = f"HTTP {exc.response.status_code}"
                logger.warning(
                    "Batch %s: failed %s (HTTP %s)",
                    batch_id,
                    item.proposal_id,
                    exc.response.status_code,
                )
        except HTTPException as exc:
            # Clean upstream failures (e.g. 404 not-pending) from proposal_service.
            item.status = "failed"
            item.error = str(exc.detail)
            logger.warning(
                "Batch %s: failed %s (%s)", batch_id, item.proposal_id, exc.detail
            )
        except Exception as exc:  # noqa: BLE001 - one bad item must not kill the batch
            item.status = "failed"
            item.error = f"{type(exc).__name__}: {exc}"
            logger.exception("Batch %s: failed %s", batch_id, item.proposal_id)
    record.status = "completed"
    record.finished_at = _now_iso()
    logger.info("Batch %s complete", batch_id)


def start_batch(proposal_ids: list[str]) -> BatchResult:
    """Register a batch and kick off approvals in the background; return at once."""
    batch_id = str(uuid.uuid4())
    _batches[batch_id] = BatchResult(
        batch_id=batch_id,
        status="running",
        started_at=_now_iso(),
        items=[BatchItem(proposal_id=pid) for pid in proposal_ids],
    )
    asyncio.create_task(_execute_batch(batch_id))
    return _batches[batch_id]


def get_batch(batch_id: str) -> BatchResult | None:
    """Return the batch's current state, or None if the id is unknown."""
    return _batches.get(batch_id)
