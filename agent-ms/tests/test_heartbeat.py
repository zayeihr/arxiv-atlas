"""Tests for the self-scheduling heartbeat.

get_agent_schedule / set_agent_schedule and the three run_*_only invokers and
decide_next_* functions are mocked, so these run with no Topic MS and no
Bedrock (same mocker.patch.object convention as test_graph.py). They cover the
per-check due/not-due decision and the independence of the three checks.

The heartbeat reads the real wall clock via datetime.now(); rather than mock
that, the "future"/"past" schedule timestamps are built RELATIVE to a real now
with a wide margin, so the comparison is unambiguous without freezing time.
"""

from datetime import datetime, timedelta, timezone

from unittest.mock import AsyncMock

from app import heartbeat


def _iso(dt: datetime) -> str:
    return dt.isoformat()


# All three checks' decide_fn returns a fixed (interval_hours, justification);
# the heartbeat doesn't care what the number is, only that it schedules from it.
def _decider(hours: float = 5.0):
    return AsyncMock(return_value=(hours, "because signals"))


def _patch_all(mocker, schedule: dict):
    """Patch get_agent_schedule to return `schedule`, and stub every run_*_only
    / decide_next_* / set_agent_schedule. Returns the mock dict for assertions.
    """
    mocker.patch.object(
        heartbeat, "get_agent_schedule", AsyncMock(return_value=schedule)
    )
    mocks = {
        "run_merge_only": mocker.patch.object(
            heartbeat, "run_merge_only", AsyncMock(return_value=[])
        ),
        "run_split_only": mocker.patch.object(
            heartbeat, "run_split_only", AsyncMock(return_value=[])
        ),
        "run_coverage_gap_only": mocker.patch.object(
            heartbeat, "run_coverage_gap_only", AsyncMock(return_value=[])
        ),
        "decide_next_merge_check": mocker.patch.object(
            heartbeat, "decide_next_merge_check", _decider()
        ),
        "decide_next_split_check": mocker.patch.object(
            heartbeat, "decide_next_split_check", _decider()
        ),
        "decide_next_coverage_gap_check": mocker.patch.object(
            heartbeat, "decide_next_coverage_gap_check", _decider()
        ),
        "set_agent_schedule": mocker.patch.object(
            heartbeat, "set_agent_schedule", AsyncMock(return_value={})
        ),
    }
    return mocks


# --------------------------------------------------------------------------- #
# _check_one: the per-check due / not-due decision
# --------------------------------------------------------------------------- #


async def test_check_one_not_due_does_nothing(mocker):
    """next_at in the future -> run_check_fn / decide_fn / write all skipped."""
    future = _iso(datetime.now(timezone.utc) + timedelta(hours=10))
    run_fn = AsyncMock()
    decide_fn = AsyncMock()
    set_schedule = mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock())

    await heartbeat._check_one(
        "merge", future, None, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    run_fn.assert_not_called()
    decide_fn.assert_not_called()
    set_schedule.assert_not_called()


async def test_check_one_first_ever_run_runs(mocker):
    """next_at is None (never scheduled) -> the check runs and reschedules."""
    run_fn = AsyncMock(return_value=[])
    decide_fn = _decider(hours=7.0)
    set_schedule = mocker.patch.object(
        heartbeat, "set_agent_schedule", AsyncMock(return_value={})
    )

    await heartbeat._check_one(
        "merge", None, None, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    run_fn.assert_awaited_once()
    decide_fn.assert_awaited_once()
    set_schedule.assert_awaited_once()


async def test_check_one_writes_only_its_own_two_fields(mocker):
    """A due check writes back exactly its next/last kwargs and nothing else."""
    past = _iso(datetime.now(timezone.utc) - timedelta(hours=10))
    set_schedule = mocker.patch.object(
        heartbeat, "set_agent_schedule", AsyncMock(return_value={})
    )

    before = datetime.now(timezone.utc)
    await heartbeat._check_one(
        "split", past, None, AsyncMock(return_value=[]), _decider(hours=3.0),
        {"next": "next_split_check_at", "last": "last_split_check_at"},
    )
    after = datetime.now(timezone.utc)

    _, kwargs = set_schedule.call_args
    assert set(kwargs) == {"next_split_check_at", "last_split_check_at"}
    # last is stamped to ~now; next is now + the decided interval (3h).
    last = datetime.fromisoformat(kwargs["last_split_check_at"])
    nxt = datetime.fromisoformat(kwargs["next_split_check_at"])
    assert before <= last <= after
    assert abs((nxt - (before + timedelta(hours=3.0))).total_seconds()) < 60


async def test_check_one_decide_fn_gets_result_and_last_at(mocker):
    """The run result and the pre-run last_at are threaded into decide_fn."""
    past = _iso(datetime.now(timezone.utc) - timedelta(hours=10))
    last_at = _iso(datetime.now(timezone.utc) - timedelta(hours=6))
    run_result = [{"kind": "merge", "proposal_id": "p1"}]
    run_fn = AsyncMock(return_value=run_result)
    decide_fn = _decider()
    mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock(return_value={}))

    await heartbeat._check_one(
        "merge", past, last_at, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    decide_fn.assert_awaited_once_with(run_result, last_at)


# --------------------------------------------------------------------------- #
# check_and_run: the three checks are independent
# --------------------------------------------------------------------------- #


async def test_all_three_due_when_never_scheduled(mocker):
    """Empty schedule (every next*/last* null) -> all three checks run."""
    mocks = _patch_all(mocker, {})

    await heartbeat.check_and_run()

    mocks["run_merge_only"].assert_awaited_once()
    mocks["run_split_only"].assert_awaited_once()
    mocks["run_coverage_gap_only"].assert_awaited_once()
    # One schedule write per check.
    assert mocks["set_agent_schedule"].await_count == 3


async def test_only_due_check_runs(mocker):
    """Merge due, split + coverage-gap not due -> only merge runs & reschedules.

    Proves the three due-checks are genuinely independent: the not-due ones
    touch neither their run_check_fn, their decide_fn, nor set_agent_schedule.
    """
    past = _iso(datetime.now(timezone.utc) - timedelta(hours=10))
    future = _iso(datetime.now(timezone.utc) + timedelta(hours=10))
    mocks = _patch_all(
        mocker,
        {
            "nextMergeCheckAt": past,  # due
            "nextSplitCheckAt": future,  # not due
            "nextCoverageGapCheckAt": future,  # not due
        },
    )

    await heartbeat.check_and_run()

    # Only merge's chain fired.
    mocks["run_merge_only"].assert_awaited_once()
    mocks["decide_next_merge_check"].assert_awaited_once()
    # The other two were left entirely alone.
    mocks["run_split_only"].assert_not_called()
    mocks["decide_next_split_check"].assert_not_called()
    mocks["run_coverage_gap_only"].assert_not_called()
    mocks["decide_next_coverage_gap_check"].assert_not_called()
    # Exactly one write, and it carried only merge's two fields.
    mocks["set_agent_schedule"].assert_awaited_once()
    _, kwargs = mocks["set_agent_schedule"].call_args
    assert set(kwargs) == {"next_merge_check_at", "last_merge_check_at"}


# --------------------------------------------------------------------------- #
# _check_one / check_and_run: the structured return shape
# --------------------------------------------------------------------------- #


async def test_check_one_returns_ran_true_shape(mocker):
    """A due check returns ran=True with every interval/justification/count field."""
    past = _iso(datetime.now(timezone.utc) - timedelta(hours=10))
    run_result = [
        {"kind": "merge", "proposal_id": "p1"},
        {"kind": "merge", "proposal_id": None},  # evaluated but not proposed
    ]
    run_fn = AsyncMock(return_value=run_result)
    decide_fn = AsyncMock(return_value=(4.0, "reasoned because signals"))
    mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock(return_value={}))

    result = await heartbeat._check_one(
        "merge", past, None, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    assert result["label"] == "merge"
    assert result["ran"] is True
    assert result["reason"] is None
    assert result["interval_hours"] == 4.0
    assert result["justification"] == "reasoned because signals"
    assert result["candidates_evaluated"] == 2
    assert result["proposals_created"] == 1  # only the one with a proposal_id
    # next_check_at is the newly computed one (~now + 4h), a real ISO string.
    assert datetime.fromisoformat(result["next_check_at"]) > datetime.now(timezone.utc)


async def test_check_one_returns_ran_false_shape(mocker):
    """A not-due check returns ran=False, reason set, everything else None.

    next_check_at is the UNCHANGED incoming timestamp (nothing was recomputed).
    """
    future = _iso(datetime.now(timezone.utc) + timedelta(hours=10))
    run_fn = AsyncMock()
    decide_fn = AsyncMock()
    mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock())

    result = await heartbeat._check_one(
        "split", future, None, run_fn, decide_fn,
        {"next": "next_split_check_at", "last": "last_split_check_at"},
    )

    assert result["label"] == "split"
    assert result["ran"] is False
    assert result["reason"] is not None
    assert result["next_check_at"] == future  # unchanged
    assert result["interval_hours"] is None
    assert result["justification"] is None
    assert result["candidates_evaluated"] is None
    assert result["proposals_created"] is None


async def test_check_and_run_returns_list_in_check_order(mocker):
    """check_and_run returns one dict per check, in merge/split/coverage_gap order."""
    mocks = _patch_all(mocker, {})

    results = await heartbeat.check_and_run()

    assert [r["label"] for r in results] == ["merge", "split", "coverage_gap"]
    assert all(r["ran"] for r in results)


# --------------------------------------------------------------------------- #
# POST /v1/heartbeat controller
# --------------------------------------------------------------------------- #


async def test_heartbeat_endpoint_forwards_results(mocker):
    """The endpoint just wraps check_and_run()'s return value in ApiResponse."""
    from app.controllers import heartbeat_v1

    fake_results = [
        {"label": "merge", "ran": True, "reason": None},
        {"label": "split", "ran": False, "reason": "not due yet — next check at X"},
        {"label": "coverage_gap", "ran": True, "reason": None},
    ]
    mocker.patch.object(
        heartbeat_v1, "check_and_run", AsyncMock(return_value=fake_results)
    )

    response = await heartbeat_v1.run_heartbeat_endpoint()

    assert response.data == fake_results


# --------------------------------------------------------------------------- #
# Regression: naive (offset-less) timestamps from Mongo round-trips
#
# heartbeat writes tz-AWARE timestamps, but a round trip through Topic MS's
# Mongo storage (BSON has no tz) strips the offset, so GET /v1/agent-schedule
# returns naive strings like "2026-07-28T14:13:00.214534". Comparing that
# against a tz-aware `now` used to raise "can't compare offset-naive and
# offset-aware datetimes" and 500 the second POST /v1/heartbeat. _parse_utc
# normalizes on read; these prove it.
# --------------------------------------------------------------------------- #


async def test_check_one_naive_future_timestamp_is_not_due(mocker):
    """A naive (no-offset) future next_at -> "not due", not a TypeError."""
    # Exactly the shape a real Mongo round-trip produces: no trailing offset.
    naive_future = (datetime.now(timezone.utc) + timedelta(hours=10)).replace(
        tzinfo=None
    ).isoformat()
    assert "+" not in naive_future  # sanity: genuinely offset-less
    run_fn = AsyncMock()
    decide_fn = AsyncMock()
    set_schedule = mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock())

    result = await heartbeat._check_one(
        "merge", naive_future, None, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    # Correctly evaluated as not-due; the check body never ran.
    assert result["ran"] is False
    run_fn.assert_not_called()
    decide_fn.assert_not_called()
    set_schedule.assert_not_called()


async def test_check_one_naive_past_timestamp_is_due(mocker):
    """The reverse: a naive past next_at -> correctly evaluated as due, runs."""
    naive_past = (datetime.now(timezone.utc) - timedelta(hours=10)).replace(
        tzinfo=None
    ).isoformat()
    assert "+" not in naive_past
    run_fn = AsyncMock(return_value=[])
    decide_fn = AsyncMock(return_value=(5.0, "ran"))
    mocker.patch.object(heartbeat, "set_agent_schedule", AsyncMock(return_value={}))

    result = await heartbeat._check_one(
        "merge", naive_past, None, run_fn, decide_fn,
        {"next": "next_merge_check_at", "last": "last_merge_check_at"},
    )

    assert result["ran"] is True
    run_fn.assert_awaited_once()
