"""Tests for the agent-schedule singleton endpoints.

Merge, split, and coverage-gap each schedule themselves independently — six
fields, one next/last pair per check. These go through the controller functions
directly (Beanie against the mongomock test DB), verifying per-field partial
updates (one field never touches the other five), first-ever-call behavior, and
that the collection stays a singleton across repeated writes.
"""

from datetime import datetime

import pytest

from app.controllers.article_v1 import (
    _SCHEDULE_FIELDS,
    AgentScheduleBody,
    get_agent_schedule_endpoint,
    put_agent_schedule_endpoint,
)
from app.models.AgentSchedule import AgentSchedule

_ALL_NULL = {f: None for f in _SCHEDULE_FIELDS}


async def test_get_all_null_when_none_exists():
    resp = await get_agent_schedule_endpoint()
    assert resp.data == _ALL_NULL


async def test_singleton_across_repeated_writes():
    """Repeated PUTs update the one doc in place, never grow the collection."""
    for i in range(1, 4):
        await put_agent_schedule_endpoint(
            AgentScheduleBody(nextMergeCheckAt=datetime(2026, 8, i))
        )
    all_docs = await AgentSchedule.find_all().to_list()
    assert len(all_docs) == 1
    assert all_docs[0].nextMergeCheckAt == datetime(2026, 8, 3)


async def test_get_reflects_all_six_fields():
    times = {f: datetime(2026, 8, 1 + i, 9, 0) for i, f in enumerate(_SCHEDULE_FIELDS)}
    await put_agent_schedule_endpoint(AgentScheduleBody(**times))

    resp = await get_agent_schedule_endpoint()
    assert resp.data == {f: t.isoformat() for f, t in times.items()}


@pytest.mark.parametrize("field", _SCHEDULE_FIELDS)
async def test_first_ever_call_single_field(field):
    """First-ever call (no doc yet) setting any ONE field works; rest stay null."""
    when = datetime(2026, 8, 1, 9, 30)
    resp = await put_agent_schedule_endpoint(AgentScheduleBody(**{field: when}))

    expected = dict(_ALL_NULL)
    expected[field] = when.isoformat()
    assert resp.data == expected

    all_docs = await AgentSchedule.find_all().to_list()
    assert len(all_docs) == 1


@pytest.mark.parametrize("field", _SCHEDULE_FIELDS)
async def test_updating_one_field_leaves_other_five_untouched(field):
    """Seed all six, then update just `field` — the other five must be preserved."""
    seeded = {f: datetime(2026, 7, 1 + i, 6, 0) for i, f in enumerate(_SCHEDULE_FIELDS)}
    await put_agent_schedule_endpoint(AgentScheduleBody(**seeded))

    new_value = datetime(2026, 12, 25, 0, 0)
    resp = await put_agent_schedule_endpoint(AgentScheduleBody(**{field: new_value}))

    for f in _SCHEDULE_FIELDS:
        expected = new_value if f == field else seeded[f]
        assert resp.data[f] == expected.isoformat(), f"{f} changed unexpectedly"
