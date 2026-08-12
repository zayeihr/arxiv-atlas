"""LangGraph state schemas for the taxonomy-maintenance graph.

There are two levels of state:

* ``OrchestratorState`` — the top-level pass. It holds the candidate work
  discovered from Topic MS (merge pairs, split topic ids) plus an accumulated
  audit trail and the list of outcomes from every subgraph invocation.
* ``MergeState`` / ``SplitState`` — per-candidate subgraph state. Each carries
  the single pair / topic being evaluated, its own tool-call log, and the
  final decision + justification for that candidate.

Everything is a ``TypedDict`` (LangGraph's native state type). List fields that
several nodes append to use ``Annotated[..., operator.add]`` so LangGraph
merges concurrent updates instead of overwriting them.
"""

import operator
from typing import Annotated, Literal, TypedDict


class ToolCall(TypedDict):
    """One recorded call to a Topic MS tool, for memory/audit."""

    tool: str
    args: dict
    # Kept small on purpose — a count or short summary, not the full payload.
    summary: str


# A single decision emitted by a subgraph, collected by the orchestrator.
Decision = Literal[
    "merge_proposed",
    "split_proposed",
    "new_topic_proposed",
    "skipped",
    "rejected",
]


class ProposedTopic(TypedDict):
    """A NEW topic a proposal would create — label plus a generated description."""

    label: str
    description: str


class CandidateResult(TypedDict):
    """The outcome of evaluating one merge pair or split topic."""

    kind: Literal["merge", "split", "coverage_gap"]
    topic_ids: list[str]
    # The NEW topic(s) this candidate would create: one for a merge, one per
    # sub-theme for a split. Empty when the candidate was skipped/rejected.
    proposed_topics: list[ProposedTopic]
    decision: Decision
    justification: str
    # Proposal id when a proposal was created, else None.
    proposal_id: str | None


class MergeState(TypedDict, total=False):
    """State for one MERGE subgraph invocation (a single topic pair)."""

    # The pair under evaluation. Each dict is {"id", "label"}.
    topic_a: dict
    topic_b: dict
    similarity: float

    # Sample articles fetched for each side (populated only if history is clean).
    samples_a: list[dict]
    samples_b: list[dict]

    tool_log: Annotated[list[ToolCall], operator.add]

    # Claude's verdict, used to route between "propose" and "reject".
    same_topic: bool
    merged_label: str
    merged_description: str

    # Filled in as the subgraph runs.
    decision: Decision
    justification: str
    proposal_id: str | None

    # Shared with OrchestratorState: the subgraph's terminal node appends its
    # CandidateResult here and LangGraph reduces it back into the parent pass.
    results: Annotated[list[CandidateResult], operator.add]


class SplitState(TypedDict, total=False):
    """State for one SPLIT subgraph invocation (a single topic that passed Gate 1)."""

    topic_id: str
    # Article count from /distribution, kept for the justification text.
    article_count: int

    coherence: float | None
    samples: list[dict]
    # Sub-themes Claude identified, each {"label", "description", "rationale"}.
    # 2-4 of them. label + description become a proposedTopics entry.
    subthemes: list[dict]

    tool_log: Annotated[list[ToolCall], operator.add]

    decision: Decision
    justification: str
    proposal_id: str | None

    # Shared with OrchestratorState (see MergeState.results).
    results: Annotated[list[CandidateResult], operator.add]


class OrchestratorState(TypedDict, total=False):
    """Top-level state for one full orchestrator pass."""

    # Discovered candidates (populated by the orchestrator node).
    merge_pairs: list[dict]  # each: {"topicA", "topicB", "similarity"}
    split_topic_ids: list[str]
    # topic_id -> article count, so the split subgraph can cite the number.
    distribution: dict

    # Only read by coverage_gap_check: scopes get_low_confidence_articles to
    # rows since this check last ran, so a standing steady-state cadence
    # doesn't re-surface the same already-evaluated articles every run. None
    # for a manual/ad-hoc full pass, which has no "last run" of its own.
    coverage_gap_since: str | None

    # Audit trail of the orchestrator's own tool calls.
    tool_log: Annotated[list[ToolCall], operator.add]

    # One entry per subgraph invocation. Subgraphs run concurrently via
    # Send(), so this must be reducer-merged.
    results: Annotated[list[CandidateResult], operator.add]

    # Set when neither gate produces a candidate.
    summary: str
