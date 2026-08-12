"""Offline tests for the agentic self-scheduler.

The LLM (_get_llm) and every Topic MS tool are mocked, so these run with no
Bedrock and no Topic MS. They cover the defensive post-processing of Claude's
verdict (clamp / swap / sample / re-clamp), the per-check signal isolation, and
the standalone single-check invokers.

Tools + _get_llm are imported into app.scheduling's namespace, so that is where
we patch them (same convention as test_graph.py).
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app import graph, scheduling
from app.configs.constants import (
    SCHEDULE_MAX_INTERVAL_HOURS,
    SCHEDULE_MIN_INTERVAL_HOURS,
)
from app.scheduling import SchedulingDecision


def _fake_llm(decision: SchedulingDecision):
    """Stand-in for `_get_llm()` whose structured output is `decision`.

    Mirrors `_get_llm().with_structured_output(Model).ainvoke(prompt)`.
    """
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=decision)
    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    return llm


def _patch_scheduling_tools(mocker, proposals=None):
    """Patch the three snapshot tools + list_proposals with safe defaults."""
    return {
        "list_proposals": mocker.patch.object(
            scheduling, "list_proposals", AsyncMock(return_value=proposals or [])
        ),
        "get_similar": mocker.patch.object(
            scheduling, "get_similar", AsyncMock(return_value=[])
        ),
        "get_distribution": mocker.patch.object(
            scheduling, "get_distribution", AsyncMock(return_value={})
        ),
        "get_low_confidence_articles": mocker.patch.object(
            scheduling, "get_low_confidence_articles", AsyncMock(return_value=[])
        ),
    }


DECIDERS = [
    scheduling.decide_next_merge_check,
    scheduling.decide_next_split_check,
    scheduling.decide_next_coverage_gap_check,
]


# --------------------------------------------------------------------------- #
# Defensive post-processing: every sampled interval stays in the hard bounds
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("decide_fn", DECIDERS)
async def test_sampled_interval_always_in_bounds(decide_fn, mocker):
    """Across many draws, every sampled interval is within [MIN, MAX].

    Statistical, not one draw: a normal in-range verdict still samples via
    random.uniform, so we run it ~50 times and assert every single sample sits
    in the hard bounds.
    """
    _patch_scheduling_tools(mocker)
    decision = SchedulingDecision(min_hours=2.0, max_hours=40.0, justification="x")
    mocker.patch.object(scheduling, "_get_llm", return_value=_fake_llm(decision))

    for _ in range(50):
        interval_hours, _just = await decide_fn([], None)
        assert SCHEDULE_MIN_INTERVAL_HOURS <= interval_hours <= SCHEDULE_MAX_INTERVAL_HOURS


async def test_inverted_range_is_swapped_not_left_broken(mocker):
    """min_hours > max_hours -> bounds are swapped before sampling.

    With min=30, max=5 (both already in [1,48]), after the swap the sampled
    value must land in [5, 30] every time — never below 5, which would prove
    the inverted range was sampled as-is (random.uniform(30, 5) is degenerate).
    """
    _patch_scheduling_tools(mocker)
    decision = SchedulingDecision(min_hours=30.0, max_hours=5.0, justification="x")
    mocker.patch.object(scheduling, "_get_llm", return_value=_fake_llm(decision))

    for _ in range(50):
        interval_hours, _just = await scheduling.decide_next_merge_check([], None)
        assert 5.0 <= interval_hours <= 30.0


async def test_range_below_bounds_is_clamped_into_range(mocker):
    """A range entirely below the hard floor (min=0.1, max=0.3) clamps up.

    Both bounds clamp to MIN, so uniform(MIN, MIN) == MIN — the result is never
    the sub-MIN raw value.
    """
    _patch_scheduling_tools(mocker)
    decision = SchedulingDecision(min_hours=0.1, max_hours=0.3, justification="x")
    mocker.patch.object(scheduling, "_get_llm", return_value=_fake_llm(decision))

    for _ in range(50):
        interval_hours, _just = await scheduling.decide_next_split_check([], None)
        assert interval_hours == SCHEDULE_MIN_INTERVAL_HOURS


async def test_range_above_bounds_is_clamped_into_range(mocker):
    """A range entirely above the hard ceiling (min=100, max=200) clamps down."""
    _patch_scheduling_tools(mocker)
    decision = SchedulingDecision(min_hours=100.0, max_hours=200.0, justification="x")
    mocker.patch.object(scheduling, "_get_llm", return_value=_fake_llm(decision))

    for _ in range(50):
        interval_hours, _just = await scheduling.decide_next_coverage_gap_check([], None)
        assert interval_hours == SCHEDULE_MAX_INTERVAL_HOURS


# --------------------------------------------------------------------------- #
# _proposal_review_stats: per-type isolation
# --------------------------------------------------------------------------- #


def test_review_stats_only_reflect_the_requested_type():
    """A mix of merge/split/new_topic proposals -> merge stats see merge only."""
    proposals = [
        {"type": "merge", "status": "approved",
         "createdAt": "2026-07-01T00:00:00+00:00",
         "modifiedAt": "2026-07-01T02:00:00+00:00"},  # 2h review
        {"type": "merge", "status": "pending"},
        {"type": "split", "status": "approved",
         "createdAt": "2026-07-01T00:00:00+00:00",
         "modifiedAt": "2026-07-01T10:00:00+00:00"},
        {"type": "new_topic", "status": "rejected",
         "createdAt": "2026-07-01T00:00:00+00:00",
         "modifiedAt": "2026-07-01T05:00:00+00:00"},
    ]
    stats = scheduling._proposal_review_stats(proposals, "merge")
    assert stats["approved"] == 1
    assert stats["rejected"] == 0  # the rejected one is a new_topic, excluded
    assert stats["pending"] == 1
    # Average review time reflects only the single resolved MERGE proposal (2h),
    # not the split's 10h or the new_topic's 5h.
    assert stats["avg_review_hours"] == pytest.approx(2.0)


def test_review_stats_avg_is_none_without_resolved():
    """No approved/rejected of this type -> avg_review_hours is None."""
    proposals = [{"type": "merge", "status": "pending"}]
    stats = scheduling._proposal_review_stats(proposals, "merge")
    assert stats["avg_review_hours"] is None


def test_review_stats_avg_handles_naive_timestamps():
    """Naive (offset-less) createdAt/modifiedAt — exactly what a Mongo round
    trip produces — still yield a correct, non-negative average review time.

    Proves _parse_utc is applied on both sides of the subtraction, so the stat
    is correct by construction rather than by the coincidence of both being
    naive.
    """
    proposals = [
        {"type": "merge", "status": "approved",
         "createdAt": "2026-07-01T00:00:00.123456",  # no offset
         "modifiedAt": "2026-07-01T03:00:00.123456"},  # 3h review, no offset
    ]
    stats = scheduling._proposal_review_stats(proposals, "merge")
    assert stats["avg_review_hours"] == pytest.approx(3.0)
    assert stats["avg_review_hours"] >= 0


async def test_merge_decision_prompt_reflects_merge_subset_only(mocker):
    """End-to-end: feed a mixed proposal list, assert the prompt Claude sees
    carries the merge-filtered counts, not the split/new_topic ones."""
    proposals = [
        {"type": "merge", "status": "approved",
         "createdAt": "2026-07-01T00:00:00+00:00",
         "modifiedAt": "2026-07-01T01:00:00+00:00"},
        {"type": "merge", "status": "pending"},
        {"type": "merge", "status": "pending"},
        # Noise from other types that must NOT show up in merge's numbers:
        {"type": "split", "status": "approved",
         "createdAt": "2026-07-01T00:00:00+00:00",
         "modifiedAt": "2026-07-01T09:00:00+00:00"},
        {"type": "new_topic", "status": "rejected"},
    ]
    _patch_scheduling_tools(mocker, proposals=proposals)
    decision = SchedulingDecision(min_hours=2.0, max_hours=5.0, justification="x")
    fake = _fake_llm(decision)
    mocker.patch.object(scheduling, "_get_llm", return_value=fake)

    await scheduling.decide_next_merge_check([], None)

    prompt = fake.with_structured_output.return_value.ainvoke.call_args.args[0]
    assert "merge proposals approved (all time): 1" in prompt
    assert "merge proposals still pending review: 2" in prompt
    assert "merge proposals rejected (all time): 0" in prompt
    # The split's 9h review time must not have leaked into merge's average.
    assert "9.0 hours" not in prompt


# --------------------------------------------------------------------------- #
# _summarize_distribution
# --------------------------------------------------------------------------- #


def test_summarize_distribution_excludes_unclassified():
    dist = {"a": 100, "b": 50, "c": 25, "unclassified": 9999}
    summary = scheduling._summarize_distribution(dist)
    assert "3 topics" in summary
    assert "largest topic holds 100" in summary


def test_summarize_distribution_empty():
    assert scheduling._summarize_distribution({"unclassified": 5}) == "0 topics"


# --------------------------------------------------------------------------- #
# _low_confidence_count_since (kept from the old scheduler)
# --------------------------------------------------------------------------- #


async def test_count_since_none_returns_zero_without_fetching(mocker):
    get_low_conf = mocker.patch.object(
        scheduling, "get_low_confidence_articles", AsyncMock()
    )
    assert await scheduling._low_confidence_count_since(None) == 0
    get_low_conf.assert_not_called()


async def test_count_since_returns_count(mocker):
    mocker.patch.object(
        scheduling,
        "get_low_confidence_articles",
        AsyncMock(return_value=[{"id": "a"}, {"id": "b"}]),
    )
    assert await scheduling._low_confidence_count_since("2026-07-20T00:00:00+00:00") == 2


# --------------------------------------------------------------------------- #
# Standalone single-check invokers: each touches only its own tools
# --------------------------------------------------------------------------- #


@pytest.fixture
def patch_graph_tools(mocker):
    """Patch every graph tool + the LLM factory with safe defaults."""
    mocks = {
        "get_similar": mocker.patch.object(
            graph, "get_similar", AsyncMock(return_value=[])
        ),
        "get_distribution": mocker.patch.object(
            graph, "get_distribution", AsyncMock(return_value={})
        ),
        "get_low_confidence_articles": mocker.patch.object(
            graph, "get_low_confidence_articles", AsyncMock(return_value=[])
        ),
        "get_sample_articles": mocker.patch.object(
            graph, "get_sample_articles", AsyncMock(return_value=[])
        ),
        "get_intra_topic_coherence": mocker.patch.object(
            graph, "get_intra_topic_coherence",
            AsyncMock(return_value={"topic_id": "t", "coherence": None}),
        ),
        "check_merge_history": mocker.patch.object(
            graph, "check_merge_history", AsyncMock(return_value=[])
        ),
        "create_proposal": mocker.patch.object(
            graph, "create_proposal",
            AsyncMock(return_value={"id": "p", "status": "pending"}),
        ),
    }
    return mocks


async def test_run_merge_only_uses_only_similar(patch_graph_tools):
    """run_merge_only calls get_similar, not get_distribution / low-confidence."""
    await graph.run_merge_only()
    patch_graph_tools["get_similar"].assert_awaited_once()
    patch_graph_tools["get_distribution"].assert_not_called()
    patch_graph_tools["get_low_confidence_articles"].assert_not_called()


async def test_run_split_only_uses_only_distribution(patch_graph_tools):
    """run_split_only calls get_distribution, not get_similar / low-confidence."""
    await graph.run_split_only()
    patch_graph_tools["get_distribution"].assert_awaited_once()
    patch_graph_tools["get_similar"].assert_not_called()
    patch_graph_tools["get_low_confidence_articles"].assert_not_called()


async def test_run_coverage_gap_only_uses_only_low_confidence(patch_graph_tools):
    """run_coverage_gap_only calls get_low_confidence_articles, not the others."""
    await graph.run_coverage_gap_only()
    patch_graph_tools["get_low_confidence_articles"].assert_awaited_once()
    patch_graph_tools["get_similar"].assert_not_called()
    patch_graph_tools["get_distribution"].assert_not_called()


async def test_run_merge_only_produces_results(patch_graph_tools, mocker):
    """A candidate pair flows through the merge subgraph into results."""
    patch_graph_tools["get_similar"].return_value = [
        {
            "topicA": {"id": "a", "label": "Cats", "description": "d"},
            "topicB": {"id": "b", "label": "Felines", "description": "d"},
            "similarity": 0.9,
        }
    ]
    verdict = graph.MergeVerdict(
        same_topic=True, merged_label="Cats", merged_description="d", justification="j"
    )
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=verdict)
    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    mocker.patch.object(graph, "_get_llm", return_value=llm)

    results = await graph.run_merge_only()

    assert len(results) == 1
    assert results[0]["kind"] == "merge"
    assert results[0]["decision"] == "merge_proposed"
