"""Runs taxonomy-maintenance passes in the background and tracks their status.

The trigger endpoint can't block for the ~tens of seconds a full pass takes, so
each pass runs as a fire-and-forget asyncio task. This module owns a small
in-memory registry of runs keyed by ``run_id`` that the status endpoint reads.

The registry is process-local and NOT durable — it is lost on restart, and in a
multi-replica deployment a poll may hit a replica that never saw the run. That
is acceptable for a manually-triggered maintenance job; durable run history is
the job of the Mongo-persistence work (task #3).
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from app.graph import build_graph
from app.models.Pass import PassResult
from app.run import _summarize

logger = logging.getLogger(__name__)

# run_id -> PassResult. Process-local; see module docstring.
_runs: dict[str, PassResult] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _execute_pass(run_id: str) -> None:
    """Run one full orchestrator pass and record the outcome under ``run_id``."""
    record = _runs[run_id]
    try:
        logger.info("Starting taxonomy-maintenance pass %s", run_id)
        final_state = await build_graph().ainvoke({})
        record.results = final_state.get("results", [])
        record.summary = _summarize(final_state)
        record.status = "completed"
        logger.info("Pass %s complete", run_id)
    except Exception as exc:  # noqa: BLE001 - report any failure to the caller
        record.status = "failed"
        record.error = f"{type(exc).__name__}: {exc}"
        logger.exception("Pass %s failed", run_id)
    finally:
        record.finished_at = _now_iso()


def trigger_pass() -> PassResult:
    """Register a new run and kick it off in the background; return immediately."""
    run_id = str(uuid.uuid4())
    _runs[run_id] = PassResult(
        run_id=run_id, status="running", started_at=_now_iso()
    )
    # Fire-and-forget; the task updates the registry as it progresses.
    asyncio.create_task(_execute_pass(run_id))
    return _runs[run_id]


def get_pass(run_id: str) -> PassResult | None:
    """Return the run's current state, or None if the id is unknown."""
    return _runs.get(run_id)
