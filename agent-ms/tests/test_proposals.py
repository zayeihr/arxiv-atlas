"""Tests for the proposal review/resolve service.

The Topic MS tool calls are mocked, so these run with no Topic MS. They cover
listing, approve/reject forwarding, and the one-shot 404 mapping.
"""

from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

from app.services import proposal_service


def _http_status_error(code: int) -> httpx.HTTPStatusError:
    """Build an httpx.HTTPStatusError carrying the given status code."""
    request = httpx.Request("POST", "http://topic-ms/v1/proposals/x/approve")
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError("error", request=request, response=response)


async def test_list_forwards_status(mocker):
    listed = [{"_id": "p1", "type": "merge", "status": "pending"}]
    mock = mocker.patch.object(
        proposal_service, "list_proposals", AsyncMock(return_value=listed)
    )

    result = await proposal_service.list_for_review("pending")

    assert result == listed
    mock.assert_awaited_once_with("pending")


async def test_approve_returns_resolution(mocker):
    mocker.patch.object(
        proposal_service,
        "approve_proposal",
        AsyncMock(return_value={"id": "p1", "status": "approved"}),
    )

    resolution = await proposal_service.approve("p1")

    assert resolution.id == "p1"
    assert resolution.status == "approved"


async def test_reject_returns_resolution(mocker):
    mocker.patch.object(
        proposal_service,
        "reject_proposal",
        AsyncMock(return_value={"id": "p1", "status": "rejected"}),
    )

    resolution = await proposal_service.reject("p1")

    assert resolution.status == "rejected"


async def test_approve_maps_404_to_http_exception(mocker):
    """Topic MS's one-shot 404 (not pending / unknown) becomes a clean 404."""
    mocker.patch.object(
        proposal_service,
        "approve_proposal",
        AsyncMock(side_effect=_http_status_error(404)),
    )

    with pytest.raises(HTTPException) as exc_info:
        await proposal_service.approve("missing")

    assert exc_info.value.status_code == 404
    assert "no longer pending" in exc_info.value.detail


async def test_approve_reraises_non_404(mocker):
    """A non-404 upstream error is not swallowed — it propagates."""
    mocker.patch.object(
        proposal_service,
        "approve_proposal",
        AsyncMock(side_effect=_http_status_error(500)),
    )

    with pytest.raises(httpx.HTTPStatusError):
        await proposal_service.approve("p1")
