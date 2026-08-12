"""Tests for the background batch-approval service.

The proposal approve() call is mocked, so these run with no Topic MS. They cover
sequential per-item status, that a failure doesn't stop the batch, and the
registry (start/get).
"""

from unittest.mock import AsyncMock

import httpx
from fastapi import HTTPException

from app.models.Batch import BatchItem, BatchResult
from app.services import batch_service


def _http_status_error(code: int) -> httpx.HTTPStatusError:
    """Build an httpx.HTTPStatusError carrying the given status code."""
    request = httpx.Request("POST", "http://topic-ms/v1/proposals/x/approve")
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


async def test_execute_batch_all_approved(mocker):
    mocker.patch.object(batch_service, "approve", AsyncMock(return_value=None))
    record = BatchResult(
        batch_id="b1",
        status="running",
        started_at="t0",
        items=[BatchItem(proposal_id="p1"), BatchItem(proposal_id="p2")],
    )
    batch_service._batches["b1"] = record

    await batch_service._execute_batch("b1")

    assert record.status == "completed"
    assert record.finished_at is not None
    assert [it.status for it in record.items] == ["approved", "approved"]


async def test_execute_batch_failure_does_not_stop_rest(mocker):
    """A failed proposal is marked failed with its error; later items still run."""
    # p1 raises a clean HTTPException (e.g. 404 not-pending), p2 succeeds.
    mocker.patch.object(
        batch_service,
        "approve",
        AsyncMock(
            side_effect=[
                HTTPException(status_code=404, detail="not pending"),
                None,
            ]
        ),
    )
    record = BatchResult(
        batch_id="b2",
        status="running",
        started_at="t0",
        items=[BatchItem(proposal_id="p1"), BatchItem(proposal_id="p2")],
    )
    batch_service._batches["b2"] = record

    await batch_service._execute_batch("b2")

    assert record.status == "completed"
    assert record.items[0].status == "failed"
    assert record.items[0].error == "not pending"
    assert record.items[1].status == "approved"


async def test_execute_batch_unexpected_error_marked_failed(mocker):
    mocker.patch.object(
        batch_service, "approve", AsyncMock(side_effect=RuntimeError("boom"))
    )
    record = BatchResult(
        batch_id="b3",
        status="running",
        started_at="t0",
        items=[BatchItem(proposal_id="p1")],
    )
    batch_service._batches["b3"] = record

    await batch_service._execute_batch("b3")

    assert record.items[0].status == "failed"
    assert "boom" in record.items[0].error


async def test_execute_batch_409_auto_rejects_stale(mocker):
    """A 409 on approve (stale input) -> the item is auto-rejected, not failed.

    reject() is called to clear it non-destructively, and the batch continues
    to the next item.
    """
    # p1 approval 409s (its source topic was already merged away); p2 approves.
    mocker.patch.object(
        batch_service,
        "approve",
        AsyncMock(side_effect=[_http_status_error(409), None]),
    )
    reject = mocker.patch.object(batch_service, "reject", AsyncMock(return_value=None))
    record = BatchResult(
        batch_id="b4",
        status="running",
        started_at="t0",
        items=[BatchItem(proposal_id="p1"), BatchItem(proposal_id="p2")],
    )
    batch_service._batches["b4"] = record

    await batch_service._execute_batch("b4")

    assert record.status == "completed"
    assert record.items[0].status == "auto_rejected"
    assert record.items[1].status == "approved"
    # The stale proposal was rejected, exactly once, by its id.
    reject.assert_awaited_once_with("p1")


async def test_execute_batch_non_409_http_error_stays_failed(mocker):
    """A non-409 httpx error (e.g. 500) is a real failure -> failed, NOT rejected."""
    mocker.patch.object(
        batch_service, "approve", AsyncMock(side_effect=_http_status_error(500))
    )
    reject = mocker.patch.object(batch_service, "reject", AsyncMock())
    record = BatchResult(
        batch_id="b5",
        status="running",
        started_at="t0",
        items=[BatchItem(proposal_id="p1")],
    )
    batch_service._batches["b5"] = record

    await batch_service._execute_batch("b5")

    assert record.items[0].status == "failed"
    # A transient/unexpected error must NOT be auto-rejected — it's retryable.
    reject.assert_not_called()


def test_start_batch_registers_items_and_get(mocker):
    """start_batch registers a running batch with one pending item per id."""
    # Avoid actually scheduling the background task in this sync test; close the
    # coroutine we intercept so it isn't reported as "never awaited".
    def _swallow(coro):
        coro.close()

    mocker.patch.object(batch_service.asyncio, "create_task", side_effect=_swallow)

    result = batch_service.start_batch(["p1", "p2", "p3"])

    assert result.status == "running"
    assert [it.proposal_id for it in result.items] == ["p1", "p2", "p3"]
    assert all(it.status == "pending" for it in result.items)
    # Retrievable from the registry by id.
    assert batch_service.get_batch(result.batch_id) is result


def test_get_batch_unknown_returns_none():
    assert batch_service.get_batch("does-not-exist") is None
