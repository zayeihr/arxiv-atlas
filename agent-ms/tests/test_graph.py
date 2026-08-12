"""Offline tests for the taxonomy-maintenance graph.

Every Topic MS tool call and the Claude reasoning call are mocked, so these run
with no Topic MS and no Bedrock. They exercise the real orchestrator gating,
subgraph routing, and result aggregation.

The graph imports its tools and `_get_llm` into the `app.graph` namespace, so
that is where we patch them.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from app import graph
from app.graph import (
    CoverageGapVerdict,
    MergeVerdict,
    ProposedNewTopic,
    SplitVerdict,
    build_graph,
)


def _fake_llm(verdict):
    """Build a stand-in for `_get_llm()` whose structured output is `verdict`.

    Mirrors the real call chain: `_get_llm().with_structured_output(Model).ainvoke(prompt)`.
    """
    structured = MagicMock()
    structured.ainvoke = AsyncMock(return_value=verdict)
    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=structured)
    return llm


@pytest.fixture
def patch_tools(mocker):
    """Patch every tool + the LLM factory with safe defaults; return the mocks."""
    mocks = {
        "get_similar": mocker.patch.object(graph, "get_similar", AsyncMock(return_value=[])),
        "get_distribution": mocker.patch.object(
            graph, "get_distribution", AsyncMock(return_value={})
        ),
        "check_merge_history": mocker.patch.object(
            graph, "check_merge_history", AsyncMock(return_value=[])
        ),
        "get_sample_articles": mocker.patch.object(
            graph,
            "get_sample_articles",
            AsyncMock(return_value=[{"id": "x", "title": "t", "summarizedText": "s"}]),
        ),
        "get_intra_topic_coherence": mocker.patch.object(
            graph,
            "get_intra_topic_coherence",
            AsyncMock(return_value={"topic_id": "t", "coherence": None}),
        ),
        # Default: no low-confidence articles, so every test that doesn't care
        # about coverage-gap gets the "skipped, below minimum" branch (no Claude
        # call, no network) rather than an unpatched attribute error.
        "get_low_confidence_articles": mocker.patch.object(
            graph, "get_low_confidence_articles", AsyncMock(return_value=[])
        ),
        "create_proposal": mocker.patch.object(
            graph,
            "create_proposal",
            AsyncMock(return_value={"id": "prop-1", "status": "pending"}),
        ),
    }
    return mocks


async def test_healthy_taxonomy(patch_tools):
    """No merge/split candidates -> healthy summary, no merge/split results.

    The coverage-gap check runs every pass, so results is never truly empty;
    filter it out to judge "healthy", and assert its one entry is a skip
    (the fixture patches zero low-confidence articles, below the minimum).
    """
    state = await build_graph().ainvoke({})

    non_coverage = [r for r in state["results"] if r["kind"] != "coverage_gap"]
    assert non_coverage == []
    assert "healthy" in state["summary"].lower()

    coverage = [r for r in state["results"] if r["kind"] == "coverage_gap"]
    assert len(coverage) == 1
    assert coverage[0]["decision"] == "skipped"
    patch_tools["create_proposal"].assert_not_called()


async def test_merge_skipped_when_previously_rejected(patch_tools, mocker):
    """A prior rejection short-circuits to a skip: no sampling, no Claude, no proposal."""
    patch_tools["get_similar"].return_value = [
        {
            "topicA": {"id": "a", "label": "Cats", "description": "About cats."},
            "topicB": {"id": "b", "label": "Felines", "description": "About felines."},
            "similarity": 0.91,
        }
    ]
    patch_tools["check_merge_history"].return_value = [{"id": "old", "status": "rejected"}]
    llm = mocker.patch.object(graph, "_get_llm")

    state = await build_graph().ainvoke({})

    # Coverage-gap always contributes one entry too; isolate the merge result.
    merge_results = [r for r in state["results"] if r["kind"] == "merge"]
    assert len(merge_results) == 1
    result = merge_results[0]
    assert result["decision"] == "skipped"
    # The gate ran before any expensive work.
    patch_tools["get_sample_articles"].assert_not_called()
    llm.assert_not_called()
    patch_tools["create_proposal"].assert_not_called()


async def test_merge_proposed_when_claude_agrees(patch_tools, mocker):
    """Clean history + Claude says same_topic -> a merge proposal is created."""
    patch_tools["get_similar"].return_value = [
        {
            "topicA": {"id": "a", "label": "Cats", "description": "About cats."},
            "topicB": {"id": "b", "label": "Felines", "description": "About felines."},
            "similarity": 0.91,
        }
    ]
    verdict = MergeVerdict(
        same_topic=True,
        merged_label="Cats & Felines",
        merged_description="Coverage of domestic cats and felines generally.",
        justification="Same content.",
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    result = next(r for r in state["results"] if r["kind"] == "merge")
    assert result["decision"] == "merge_proposed"
    assert result["proposal_id"] == "prop-1"
    # The new merged topic carries both a label and a generated description.
    assert result["proposed_topics"] == [
        {
            "label": "Cats & Felines",
            "description": "Coverage of domestic cats and felines generally.",
        }
    ]
    patch_tools["create_proposal"].assert_awaited_once()
    _, kwargs = patch_tools["create_proposal"].call_args
    assert kwargs["proposal_type"] == "merge"
    assert kwargs["topic_ids"] == ["a", "b"]
    assert kwargs["proposed_topics"] == [
        {
            "label": "Cats & Felines",
            "description": "Coverage of domestic cats and felines generally.",
        }
    ]
    assert "proposed_labels" not in kwargs


async def test_merge_rejected_when_claude_disagrees(patch_tools, mocker):
    """Clean history but Claude says not the same topic -> rejected, no proposal."""
    patch_tools["get_similar"].return_value = [
        {
            "topicA": {"id": "a", "label": "Apple (fruit)", "description": "The fruit."},
            "topicB": {"id": "b", "label": "Apple (company)", "description": "The company."},
            "similarity": 0.88,
        }
    ]
    verdict = MergeVerdict(
        same_topic=False,
        merged_label="",
        merged_description="",
        justification="Different domains.",
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    merge_result = next(r for r in state["results"] if r["kind"] == "merge")
    assert merge_result["decision"] == "rejected"
    patch_tools["create_proposal"].assert_not_called()


async def test_split_skipped_when_coherent(patch_tools, mocker):
    """Big topic but coherence >= threshold -> skipped without calling Claude."""
    # 12 topics; the target is the largest and clears the absolute floor (80).
    dist = {f"t{i}": 10 for i in range(11)}
    dist["big"] = 500
    dist["unclassified"] = 999
    patch_tools["get_distribution"].return_value = dist
    patch_tools["get_intra_topic_coherence"].return_value = {
        "topic_id": "big",
        "coherence": 0.80,  # >= 0.55 threshold
    }
    llm = mocker.patch.object(graph, "_get_llm")

    state = await build_graph().ainvoke({})

    split_results = [r for r in state["results"] if r["kind"] == "split"]
    assert len(split_results) == 1
    assert split_results[0]["decision"] == "skipped"
    llm.assert_not_called()
    patch_tools["create_proposal"].assert_not_called()


async def test_split_proposed_when_incoherent_and_stable(patch_tools, mocker):
    """Big + incoherent topic + a stable split -> a split proposal is created."""
    dist = {f"t{i}": 10 for i in range(11)}
    dist["big"] = 500
    patch_tools["get_distribution"].return_value = dist
    patch_tools["get_intra_topic_coherence"].return_value = {
        "topic_id": "big",
        "coherence": 0.20,  # below 0.55 -> split-worthy
    }
    verdict = SplitVerdict(
        stable_split=True,
        subthemes=[
            {"label": "Sub A", "description": "First sub-theme.", "rationale": "r1"},
            {"label": "Sub B", "description": "Second sub-theme.", "rationale": "r2"},
        ],
        justification="Two clear clusters.",
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    split_results = [r for r in state["results"] if r["kind"] == "split"]
    assert split_results[0]["decision"] == "split_proposed"
    # One proposed topic per sub-theme, each with a label and a description.
    assert split_results[0]["proposed_topics"] == [
        {"label": "Sub A", "description": "First sub-theme."},
        {"label": "Sub B", "description": "Second sub-theme."},
    ]
    _, kwargs = patch_tools["create_proposal"].call_args
    assert kwargs["proposal_type"] == "split"
    assert kwargs["topic_ids"] == ["big"]
    assert kwargs["proposed_topics"] == [
        {"label": "Sub A", "description": "First sub-theme."},
        {"label": "Sub B", "description": "Second sub-theme."},
    ]
    assert "proposed_labels" not in kwargs


# --------------------------------------------------------------------------- #
# Coverage-gap check
# --------------------------------------------------------------------------- #


def _low_conf_articles(n):
    """n stand-in low-confidence articles, shape matching the tool's contract."""
    return [
        {"id": f"a{i}", "title": f"t{i}", "summarizedText": f"s{i}", "topicId": "forced"}
        for i in range(n)
    ]


def _coverage_result(state):
    """The single coverage_gap entry the check contributes to every pass."""
    coverage = [r for r in state["results"] if r["kind"] == "coverage_gap"]
    assert len(coverage) == 1
    return coverage[0]


async def test_coverage_gap_skipped_below_minimum(patch_tools, mocker):
    """Fewer than the minimum low-confidence articles -> skipped, no Claude call."""
    patch_tools["get_low_confidence_articles"].return_value = _low_conf_articles(9)
    llm = mocker.patch.object(graph, "_get_llm")

    state = await build_graph().ainvoke({})

    result = _coverage_result(state)
    assert result["decision"] == "skipped"
    assert result["topic_ids"] == []
    assert result["proposed_topics"] == []
    llm.assert_not_called()
    patch_tools["create_proposal"].assert_not_called()


async def test_coverage_gap_rejected_when_no_pattern(patch_tools, mocker):
    """Enough articles but Claude finds no pattern -> rejected, no proposal."""
    patch_tools["get_low_confidence_articles"].return_value = _low_conf_articles(12)
    verdict = CoverageGapVerdict(
        has_pattern=False, new_topics=[], justification="Just scattered noise."
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    result = _coverage_result(state)
    assert result["decision"] == "rejected"
    assert result["proposal_id"] is None
    patch_tools["create_proposal"].assert_not_called()


async def test_coverage_gap_proposes_new_topic(patch_tools, mocker):
    """Enough articles + a real pattern -> a new_topic proposal with empty topic_ids."""
    patch_tools["get_low_confidence_articles"].return_value = _low_conf_articles(15)
    verdict = CoverageGapVerdict(
        has_pattern=True,
        new_topics=[
            ProposedNewTopic(
                label="Emerging Theme",
                description="Coverage of an emerging theme the taxonomy lacks.",
                supporting_article_ids=["a1", "a2", "a3"],
            )
        ],
        justification="A coherent cluster with no matching topic.",
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    result = _coverage_result(state)
    assert result["decision"] == "new_topic_proposed"
    assert result["proposal_id"] == "prop-1"
    assert result["proposed_topics"] == [
        {
            "label": "Emerging Theme",
            "description": "Coverage of an emerging theme the taxonomy lacks.",
        }
    ]
    patch_tools["create_proposal"].assert_awaited_once()
    _, kwargs = patch_tools["create_proposal"].call_args
    assert kwargs["proposal_type"] == "new_topic"
    assert kwargs["topic_ids"] == []
    assert kwargs["proposed_topics"] == [
        {
            "label": "Emerging Theme",
            "description": "Coverage of an emerging theme the taxonomy lacks.",
        }
    ]
    # Every fetched low-confidence article id is forwarded so Topic MS can
    # reclassify the cluster against the new topic on approve.
    assert kwargs["article_ids"] == [f"a{i}" for i in range(15)]


async def test_coverage_gap_drops_empty_description_before_proposing(patch_tools, mocker):
    """A new_topics entry with a blank description is dropped before create_proposal.

    Guards the empty-description -> Cohere embed 500 bug Topic MS's journey hit.
    Here the ONLY proposed topic has a whitespace description, so after the guard
    drops it the list is empty and the check falls back to rejected (no proposal).
    """
    patch_tools["get_low_confidence_articles"].return_value = _low_conf_articles(15)
    verdict = CoverageGapVerdict(
        has_pattern=True,
        new_topics=[
            ProposedNewTopic(
                label="Blank One",
                description="   ",  # whitespace-only -> must be dropped
                supporting_article_ids=["a1", "a2"],
            )
        ],
        justification="Pattern found but description came back blank.",
    )
    mocker.patch.object(graph, "_get_llm", return_value=_fake_llm(verdict))

    state = await build_graph().ainvoke({})

    result = _coverage_result(state)
    # Dropping the only (empty-description) topic leaves nothing to propose.
    assert result["decision"] == "rejected"
    assert result["proposed_topics"] == []
    patch_tools["create_proposal"].assert_not_called()


def _pair(a_id, b_id, sim):
    return {
        "topicA": {"id": a_id, "label": a_id, "description": ""},
        "topicB": {"id": b_id, "label": b_id, "description": ""},
        "similarity": sim,
    }


def test_dedupe_drops_merge_pair_sharing_a_topic():
    """A topic can be in at most one merge; the lower-priority pair is dropped."""
    # 'x' appears in both pairs; the first (higher similarity, listed first) wins.
    pairs = [_pair("x", "a", 0.95), _pair("x", "b", 0.90)]
    kept_pairs, kept_splits = graph._dedupe_candidates(pairs, [])
    assert len(kept_pairs) == 1
    assert kept_pairs[0]["topicB"]["id"] == "a"
    assert kept_splits == []


def test_dedupe_keeps_disjoint_merges():
    """Pairs that share no topic are all kept."""
    pairs = [_pair("a", "b", 0.95), _pair("c", "d", 0.90)]
    kept_pairs, _ = graph._dedupe_candidates(pairs, [])
    assert len(kept_pairs) == 2


def test_dedupe_drops_split_claimed_by_merge():
    """A topic being merged can't also be split in the same pass."""
    pairs = [_pair("a", "b", 0.95)]
    kept_pairs, kept_splits = graph._dedupe_candidates(pairs, ["a", "c"])
    assert len(kept_pairs) == 1
    # 'a' is claimed by the merge and dropped; 'c' survives.
    assert kept_splits == ["c"]


def test_split_candidates_gate():
    """Gate 1 in isolation: 90th percentile AND >= SPLIT_ABSOLUTE_FLOOR; skips 'unclassified'."""
    # Ten small topics + one huge; 'unclassified' must never qualify.
    dist = {f"t{i}": 5 for i in range(10)}
    dist["huge"] = 5000
    dist["unclassified"] = 100000
    assert graph._split_candidates(dist) == ["huge"]

    # A large count that still fails the absolute floor is excluded.
    assert graph._split_candidates({"a": 10, "b": 20}) == []
