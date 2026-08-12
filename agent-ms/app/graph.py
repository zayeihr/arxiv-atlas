"""The LangGraph StateGraph that maintains the topic taxonomy.

Shape:

    ORCHESTRATOR ──(fan out via Send)──> MERGE subgraph  (one per similar pair)
                 └─(fan out via Send)──> SPLIT subgraph  (one per Gate-1 topic)

The orchestrator does the cheap, code-only gating (similarity lookup, the split
size gate) and then hands each surviving candidate to a subgraph. The subgraphs
own the expensive work — the memory check, article sampling, and the Claude
reasoning call — and each writes exactly one CandidateResult back into the
shared ``results`` channel.

Claude runs on Bedrock via langchain-aws. Auth is AWS_REGION +
AWS_BEARER_TOKEN_BEDROCK (the token is read from the environment by botocore),
matching Topic MS's setup. No sampling params are set — current Claude models on
Bedrock reject temperature/top_p, and adaptive thinking handles depth.
"""

import logging
import math
import os
from functools import lru_cache

from langchain_aws import ChatBedrockConverse
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from app.configs.constants import (
    AWS_BEARER_TOKEN_BEDROCK,
    AWS_REGION,
    BEDROCK_MODEL_ID,
    MERGE_SIMILARITY_THRESHOLD,
    SPLIT_ABSOLUTE_FLOOR,
    SPLIT_COHERENCE_THRESHOLD,
    SPLIT_PERCENTILE,
)
from app.state import (
    CandidateResult,
    Decision,
    MergeState,
    OrchestratorState,
    SplitState,
)
from app.tools import (
    check_merge_history,
    create_proposal,
    get_distribution,
    get_intra_topic_coherence,
    get_low_confidence_articles,
    get_sample_articles,
    get_similar,
)

logger = logging.getLogger(__name__)

# How many articles to sample per topic before asking Claude to reason.
_SAMPLE_SIZE = 10



# Claude (Bedrock) reasoning helpers



class MergeVerdict(BaseModel):
    """Claude's judgement on whether two topics are genuinely the same topic."""

    same_topic: bool = Field(
        description=(
            "True only if the ACTUAL ARTICLE CONTENT of both topics covers the "
            "same subject. Similar labels alone are NOT enough."
        )
    )
    merged_label: str = Field(
        description="A single label for the merged topic if same_topic is true, else ''."
    )
    merged_description: str = Field(
        description=(
            "A one-to-two sentence description of the merged topic's subject "
            "matter, written to stand alone as the new topic's description. "
            "Empty string if same_topic is false."
        )
    )
    justification: str = Field(
        description="One or two sentences explaining the decision, citing article content."
    )


class SubTheme(BaseModel):
    label: str = Field(description="A concise label for this sub-theme.")
    description: str = Field(
        description=(
            "A one-to-two sentence description of this sub-theme's subject "
            "matter, written to stand alone as the new topic's description."
        )
    )
    rationale: str = Field(description="Why this is a distinct coherent sub-theme.")


class SplitVerdict(BaseModel):
    """Claude's judgement on how (or whether) to split an incoherent topic."""

    stable_split: bool = Field(
        description=(
            "True only if the articles genuinely separate into 2-4 distinct "
            "sub-themes. False if they are a single fuzzy blob with no clean split."
        )
    )
    subthemes: list[SubTheme] = Field(
        description="The 2-4 sub-themes if stable_split is true, else an empty list."
    )
    justification: str = Field(
        description="One or two sentences explaining the decision."
    )


@lru_cache(maxsize=1)
def _get_llm() -> ChatBedrockConverse:
    """Build the Bedrock chat model once and reuse it.

    botocore reads AWS_BEARER_TOKEN_BEDROCK from os.environ, but our token is
    loaded from .env into the pydantic Settings object — those are not the same
    place. Bridge it into os.environ (without clobbering a value already set in
    the real environment) before constructing the client.
    """
    if AWS_BEARER_TOKEN_BEDROCK and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = AWS_BEARER_TOKEN_BEDROCK
    return ChatBedrockConverse(model=BEDROCK_MODEL_ID, region_name=AWS_REGION)


def _summarize_articles(articles: list[dict]) -> str:
    """Compact a sample into a prompt-friendly block of title + summary lines."""
    lines = []
    for a in articles:
        title = a.get("title", "(untitled)")
        summary = a.get("summarizedText", "")
        lines.append(f"- {title}: {summary}")
    return "\n".join(lines) if lines else "(no articles)"



# ORCHESTRATOR node



def _split_candidates(distribution: dict) -> list[str]:
    """Gate 1, in code: 90th percentile of counts AND >= SPLIT_ABSOLUTE_FLOOR.

    The "unclassified" bucket is not a real topic, so it never qualifies.
    """
    counts = {
        topic_id: count
        for topic_id, count in distribution.items()
        if topic_id != "unclassified"
    }
    if not counts:
        return []

    ordered = sorted(counts.values())
    # Nearest-rank percentile: rank = ceil(P/100 * N), 1-indexed, so the value
    # at that rank is the smallest count in the top (100-P)% of topics.
    rank = math.ceil(SPLIT_PERCENTILE / 100 * len(ordered))
    percentile_value = ordered[rank - 1]

    return [
        topic_id
        for topic_id, count in counts.items()
        if count >= percentile_value and count >= SPLIT_ABSOLUTE_FLOOR
    ]


def _dedupe_candidates(
    similar: list[dict], split_ids: list[str]
) -> tuple[list[dict], list[str]]:
    """Drop candidates that share a topic, so no topic is operated on twice.

    Approving one merge deletes its topics, so a second candidate that reuses
    one of them would run against an already-deleted topic (server-side that
    either errors or creates a bad overlapping topic). We prevent that here by
    letting each topic take part in at most ONE operation per pass:

    * Merge pairs are kept greedily in the order Topic MS returns them (highest
      similarity first); a pair is dropped if either of its topics was already
      claimed by a kept merge.
    * A split candidate is dropped if its topic was claimed by a kept merge —
      you can't split a topic a merge is about to delete.

    Returns the filtered (merge_pairs, split_topic_ids). Anything dropped is
    logged so the truncation isn't silent.
    """
    claimed: set[str] = set()
    kept_pairs: list[dict] = []
    for pair in similar:
        a_id, b_id = pair["topicA"]["id"], pair["topicB"]["id"]
        if a_id in claimed or b_id in claimed:
            logger.info(
                "Dropping merge pair (%s, %s): a topic is already claimed this pass",
                a_id,
                b_id,
            )
            continue
        claimed.update((a_id, b_id))
        kept_pairs.append(pair)

    kept_splits: list[str] = []
    for topic_id in split_ids:
        if topic_id in claimed:
            logger.info(
                "Dropping split of %s: topic is claimed by a merge this pass",
                topic_id,
            )
            continue
        kept_splits.append(topic_id)

    return kept_pairs, kept_splits


async def orchestrator(state: OrchestratorState) -> dict:
    """Discover merge pairs and split candidates from Topic MS.

    Pure discovery + code-only gating. Routing to the subgraphs happens in the
    conditional edge (`fan_out`) that reads the fields set here.
    """
    similar = await get_similar(threshold=MERGE_SIMILARITY_THRESHOLD)
    distribution = await get_distribution()
    split_ids = _split_candidates(distribution)

    # No topic may be operated on twice in one pass (see _dedupe_candidates).
    raw_pair_count, raw_split_count = len(similar), len(split_ids)
    similar, split_ids = _dedupe_candidates(similar, split_ids)

    tool_log = [
        {
            "tool": "get_similar",
            "args": {"threshold": MERGE_SIMILARITY_THRESHOLD},
            "summary": (
                f"{raw_pair_count} pair(s) above threshold; "
                f"{len(similar)} kept after de-conflicting"
            ),
        },
        {
            "tool": "get_distribution",
            "args": {},
            "summary": (
                f"{len(distribution)} bucket(s); "
                f"{raw_split_count} topic(s) passed Gate 1, "
                f"{len(split_ids)} kept after de-conflicting"
            ),
        },
    ]

    update: dict = {
        "merge_pairs": similar,
        "split_topic_ids": split_ids,
        "distribution": distribution,
        "tool_log": tool_log,
    }
    if not similar and not split_ids:
        update["summary"] = "Taxonomy healthy: no merge or split candidates found."
    return update


def fan_out(state: OrchestratorState):
    """Conditional edge: emit one Send per candidate, or end if there are none."""
    sends = []

    for pair in state.get("merge_pairs", []):
        sends.append(
            Send(
                "merge_subgraph",
                {
                    "topic_a": pair["topicA"],
                    "topic_b": pair["topicB"],
                    "similarity": pair.get("similarity"),
                },
            )
        )

    distribution = state.get("distribution", {})
    for topic_id in state.get("split_topic_ids", []):
        sends.append(
            Send(
                "split_subgraph",
                {
                    "topic_id": topic_id,
                    "article_count": distribution.get(topic_id, 0),
                },
            )
        )

    # No candidates -> go straight to the terminal summary node.
    return sends or [Send("finalize", state)]


def finalize(state: OrchestratorState) -> dict:
    """Terminal node for the healthy-taxonomy case (no candidates)."""
    # The summary was already set by the orchestrator; nothing to add.
    return {}



# MERGE subgraph



async def merge_check_history(state: MergeState) -> dict:
    """Gate the pair on memory FIRST — before any sampling or Claude call."""
    ids = [state["topic_a"]["id"], state["topic_b"]["id"]]
    rejected = await check_merge_history(ids)
    return {
        "tool_log": [
            {
                "tool": "check_merge_history",
                "args": {"topic_ids": ids},
                "summary": f"{len(rejected)} prior rejection(s)",
            }
        ],
        # Stash the verdict so the router can read it without a re-fetch.
        "same_topic": None if not rejected else False,
    }


def merge_after_history(state: MergeState) -> str:
    """Route: skip if this exact pair was already rejected, else sample."""
    # merge_check_history sets same_topic=False when a rejection exists.
    if state.get("same_topic") is False:
        return "merge_skip"
    return "merge_sample"


def merge_skip(state: MergeState) -> dict:
    """A prior rejection exists — log the skip, create no proposal, call no Claude."""
    a, b = state["topic_a"], state["topic_b"]
    justification = (
        f"Skipped merge of '{a['label']}' + '{b['label']}': this pair was "
        f"already rejected in a prior proposal."
    )
    return {
        "decision": "skipped",
        "justification": justification,
        "proposal_id": None,
        "results": [_merge_result(state, "skipped", justification, proposal_id=None)],
    }


async def merge_sample(state: MergeState) -> dict:
    """Fetch sample articles for both topics."""
    a_id, b_id = state["topic_a"]["id"], state["topic_b"]["id"]
    samples_a = await get_sample_articles(a_id, n=_SAMPLE_SIZE)
    samples_b = await get_sample_articles(b_id, n=_SAMPLE_SIZE)
    return {
        "samples_a": samples_a,
        "samples_b": samples_b,
        "tool_log": [
            {
                "tool": "get_sample_articles",
                "args": {"topic_id": a_id, "n": _SAMPLE_SIZE},
                "summary": f"{len(samples_a)} article(s)",
            },
            {
                "tool": "get_sample_articles",
                "args": {"topic_id": b_id, "n": _SAMPLE_SIZE},
                "summary": f"{len(samples_b)} article(s)",
            },
        ],
    }


async def merge_reason(state: MergeState) -> dict:
    """Ask Claude whether the two topics are genuinely the same topic."""
    a, b = state["topic_a"], state["topic_b"]
    llm = _get_llm().with_structured_output(MergeVerdict)

    prompt = (
        "You are curating a topic taxonomy. Decide whether these two topics are "
        "genuinely the SAME topic and should be merged. Similar labels are NOT "
        "sufficient — the actual article content must overlap substantially. "
        "Each topic also has an existing description; weigh it alongside the "
        "article content. If you merge them, write a fresh description for the "
        "merged topic (don't just concatenate the two existing ones).\n\n"
        f"TOPIC A — '{a['label']}':\n"
        f"  existing description: {a.get('description') or '(none)'}\n"
        f"  articles:\n{_summarize_articles(state.get('samples_a', []))}\n\n"
        f"TOPIC B — '{b['label']}':\n"
        f"  existing description: {b.get('description') or '(none)'}\n"
        f"  articles:\n{_summarize_articles(state.get('samples_b', []))}\n"
    )
    verdict: MergeVerdict = await llm.ainvoke(prompt)

    return {
        "same_topic": verdict.same_topic,
        "merged_label": verdict.merged_label,
        "merged_description": verdict.merged_description,
        "justification": verdict.justification,
        "tool_log": [
            {
                "tool": "claude.merge_reason",
                "args": {"topic_ids": [a["id"], b["id"]]},
                "summary": f"same_topic={verdict.same_topic}",
            }
        ],
    }


def merge_after_reason(state: MergeState) -> str:
    return "merge_propose" if state.get("same_topic") else "merge_reject"


async def merge_propose(state: MergeState) -> dict:
    """Claude said yes — POST a merge proposal."""
    a, b = state["topic_a"], state["topic_b"]
    proposed = _merge_proposed_topics(state)
    result = await create_proposal(
        proposal_type="merge",
        topic_ids=[a["id"], b["id"]],
        proposed_topics=proposed,
        justification=state["justification"],
    )
    proposal_id = result.get("id")
    return {
        "decision": "merge_proposed",
        "proposal_id": proposal_id,
        "tool_log": [
            {
                "tool": "create_proposal",
                "args": {"type": "merge", "topic_ids": [a["id"], b["id"]]},
                "summary": f"proposal {proposal_id} ({result.get('status')})",
            }
        ],
        "results": [
            _merge_result(state, "merge_proposed", state["justification"], proposal_id)
        ],
    }


def merge_reject(state: MergeState) -> dict:
    """Claude said no — log the reasoning, create no proposal."""
    justification = state.get("justification", "Content does not overlap.")
    return {
        "decision": "rejected",
        "proposal_id": None,
        "results": [_merge_result(state, "rejected", justification, proposal_id=None)],
    }


def _merge_proposed_topics(state: MergeState) -> list[dict]:
    """The single NEW topic a merge would create: {label, description}.

    Falls back to Topic A's label if Claude somehow returned an empty label.
    """
    a = state["topic_a"]
    return [
        {
            "label": state.get("merged_label") or a["label"],
            "description": state.get("merged_description", ""),
        }
    ]


def _merge_result(
    state: MergeState, decision: str, justification: str, proposal_id: str | None
) -> CandidateResult:
    a, b = state["topic_a"], state["topic_b"]
    # Only a proposed merge actually creates a new topic; skips/rejects don't.
    proposed = _merge_proposed_topics(state) if decision == "merge_proposed" else []
    return {
        "kind": "merge",
        "topic_ids": [a["id"], b["id"]],
        "proposed_topics": proposed,
        "decision": decision,
        "justification": justification,
        "proposal_id": proposal_id,
    }


# --------------------------------------------------------------------------- #
# SPLIT subgraph
# --------------------------------------------------------------------------- #


async def split_coherence(state: SplitState) -> dict:
    """Gate 2: fetch coherence. Coherent (or unmeasurable) topics don't split."""
    topic_id = state["topic_id"]
    result = await get_intra_topic_coherence(topic_id)
    coherence = result.get("coherence")
    return {
        "coherence": coherence,
        "tool_log": [
            {
                "tool": "get_intra_topic_coherence",
                "args": {"topic_id": topic_id},
                "summary": f"coherence={coherence}",
            }
        ],
    }


def split_after_coherence(state: SplitState) -> str:
    """Route: split only if coherence is measurable AND below the threshold."""
    coherence = state.get("coherence")
    if coherence is None or coherence >= SPLIT_COHERENCE_THRESHOLD:
        return "split_skip"
    return "split_sample"


def split_skip(state: SplitState) -> dict:
    """Coherent or unmeasurable — stop without calling Claude."""
    coherence = state.get("coherence")
    if coherence is None:
        reason = "coherence could not be measured (fewer than 2 embedded articles)"
    else:
        reason = f"coherence {coherence:.2f} is at/above the {SPLIT_COHERENCE_THRESHOLD} threshold"
    justification = f"Skipped split of topic {state['topic_id']}: {reason}."
    return {
        "decision": "skipped",
        "justification": justification,
        "proposal_id": None,
        "results": [_split_result(state, "skipped", justification, proposal_id=None)],
    }


async def split_sample(state: SplitState) -> dict:
    """Incoherent enough — fetch a sample for Claude to sub-cluster."""
    topic_id = state["topic_id"]
    samples = await get_sample_articles(topic_id, n=_SAMPLE_SIZE)
    return {
        "samples": samples,
        "tool_log": [
            {
                "tool": "get_sample_articles",
                "args": {"topic_id": topic_id, "n": _SAMPLE_SIZE},
                "summary": f"{len(samples)} article(s)",
            }
        ],
    }


async def split_reason(state: SplitState) -> dict:
    """Ask Claude to identify 2-4 distinct sub-themes."""
    llm = _get_llm().with_structured_output(SplitVerdict)
    prompt = (
        "You are curating a topic taxonomy. This topic scored low on internal "
        "coherence, so it may be several topics lumped together. Identify whether "
        "its articles separate cleanly into 2-4 distinct sub-themes. Only report a "
        "split if the separation is stable and meaningful.\n\n"
        f"ARTICLES:\n{_summarize_articles(state.get('samples', []))}\n"
    )
    verdict: SplitVerdict = await llm.ainvoke(prompt)
    subthemes = [
        {"label": s.label, "description": s.description, "rationale": s.rationale}
        for s in verdict.subthemes
    ]
    return {
        "subthemes": subthemes,
        "justification": verdict.justification,
        # Reuse the routing flag by stashing stable_split into the state.
        "decision": "split_proposed" if verdict.stable_split else "rejected",
        "tool_log": [
            {
                "tool": "claude.split_reason",
                "args": {"topic_id": state["topic_id"]},
                "summary": f"stable_split={verdict.stable_split}, {len(subthemes)} sub-theme(s)",
            }
        ],
    }


def split_after_reason(state: SplitState) -> str:
    # split_reason set decision to "split_proposed" only for a stable split.
    return (
        "split_propose" if state.get("decision") == "split_proposed" else "split_reject"
    )


async def split_propose(state: SplitState) -> dict:
    """A stable split was found — POST a split proposal."""
    topic_id = state["topic_id"]
    result = await create_proposal(
        proposal_type="split",
        topic_ids=[topic_id],
        proposed_topics=_split_proposed_topics(state),
        justification=state["justification"],
    )
    proposal_id = result.get("id")
    return {
        "decision": "split_proposed",
        "proposal_id": proposal_id,
        "tool_log": [
            {
                "tool": "create_proposal",
                "args": {"type": "split", "topic_id": topic_id},
                "summary": f"proposal {proposal_id} ({result.get('status')})",
            }
        ],
        "results": [
            _split_result(state, "split_proposed", state["justification"], proposal_id)
        ],
    }


def split_reject(state: SplitState) -> dict:
    """No stable split — log and stop, no API call."""
    justification = state.get("justification", "No stable sub-themes found.")
    return {
        "decision": "rejected",
        "proposal_id": None,
        "results": [_split_result(state, "rejected", justification, proposal_id=None)],
    }


def _split_proposed_topics(state: SplitState) -> list[dict]:
    """The NEW topics a split would create: one {label, description} per sub-theme."""
    return [
        {"label": s["label"], "description": s.get("description", "")}
        for s in state.get("subthemes", [])
    ]


def _split_result(
    state: SplitState, decision: str, justification: str, proposal_id: str | None
) -> CandidateResult:
    # Only a proposed split actually creates new topics; skips/rejects don't.
    proposed = _split_proposed_topics(state) if decision == "split_proposed" else []
    return {
        "kind": "split",
        "topic_ids": [state["topic_id"]],
        "proposed_topics": proposed,
        "decision": decision,
        "justification": justification,
        "proposal_id": proposal_id,
    }


# --------------------------------------------------------------------------- #
# COVERAGE-GAP check (runs once per pass, not fanned out per-candidate)
# --------------------------------------------------------------------------- #


class ProposedNewTopic(BaseModel):
    label: str = Field(description="A concise label for this emerging topic.")
    description: str = Field(
        description=(
            "One-to-two sentence description, written to stand alone. "
            "MUST NOT be empty — this gets embedded on approve, and Cohere "
            "rejects an empty string (this exact bug already hit Topic MS's "
            "merge/split proposals once via a migrated legacy record; do "
            "not reintroduce it here)."
        )
    )
    supporting_article_ids: list[str] = Field(
        description="Ids of the low-confidence articles that support this theme."
    )


class CoverageGapVerdict(BaseModel):
    """Claude's judgement on whether low-confidence articles reveal a real
    missing topic, or are just scattered noise."""

    has_pattern: bool = Field(
        description=(
            "True only if a MEANINGFUL SUBSET (several articles, not 2-3 "
            "stray ones) shares a genuinely coherent theme not well "
            "represented by their current forced topicId. False if these "
            "are just unrelated outliers."
        )
    )
    new_topics: list[ProposedNewTopic] = Field(
        description="1-3 new topics if has_pattern is true, else empty."
    )
    justification: str = Field(
        description="One or two sentences explaining the decision."
    )


# Below this many low-confidence articles there isn't enough signal to reason about.
_MIN_LOW_CONFIDENCE_FOR_CHECK = 10


def _coverage_gap_result(
    decision: Decision,
    justification: str,
    proposed_topics: list[dict],
    proposal_id: str | None,
) -> CandidateResult:
    """Build the single CandidateResult this check contributes to the pass.

    Unlike merge/split there is no Send()-fanned-out subgraph state to read
    from — the check runs once over the whole batch, so it constructs its
    result directly, mirroring _merge_result / _split_result. topic_ids is
    always empty: a coverage gap creates NEW topics rather than operating on
    existing ones.
    """
    return {
        "kind": "coverage_gap",
        "topic_ids": [],
        "proposed_topics": proposed_topics,
        "decision": decision,
        "justification": justification,
        "proposal_id": proposal_id,
    }


async def coverage_gap_check(state: OrchestratorState) -> dict:
    """Runs once per pass, independent of merge/split. Checks whether recent
    Claude-fallback articles reveal a topic the taxonomy is missing, instead
    of silently force-fitting them forever."""
    since = state.get("coverage_gap_since")
    articles = await get_low_confidence_articles(since=since)
    if len(articles) < _MIN_LOW_CONFIDENCE_FOR_CHECK:
        justification = (
            f"Skipped coverage-gap check: only {len(articles)} low-confidence "
            f"article(s), below the {_MIN_LOW_CONFIDENCE_FOR_CHECK} minimum."
        )
        return {
            "tool_log": [
                {
                    "tool": "get_low_confidence_articles",
                    "args": {"since": since},
                    "summary": (
                        f"{len(articles)} article(s), below minimum, no Claude call"
                    ),
                }
            ],
            "results": [_coverage_gap_result("skipped", justification, [], None)],
        }

    llm = _get_llm().with_structured_output(CoverageGapVerdict)
    prompt = (
        "These articles were all force-classified into an existing topic "
        "with low confidence — they may not actually belong there. Decide "
        "whether a meaningful subset shares a real, coherent theme that "
        "deserves its own new topic, or whether they're just scattered "
        "noise with nothing in common.\n\n"
        f"ARTICLES:\n{_summarize_articles(articles)}"
    )
    verdict: CoverageGapVerdict = await llm.ainvoke(prompt)

    tool_log = [
        {
            "tool": "get_low_confidence_articles",
            "args": {"since": since},
            "summary": f"{len(articles)} article(s)",
        },
        {
            "tool": "claude.coverage_gap_check",
            "args": {},
            "summary": (
                f"has_pattern={verdict.has_pattern}, "
                f"{len(verdict.new_topics)} topic(s)"
            ),
        },
    ]

    # Defensively drop any topic with a blank/whitespace-only description
    # BEFORE proposing. This is the empty-description -> Cohere embed 500 bug
    # Topic MS's journey already paid to learn; the prompt instruction alone
    # is not a guarantee. If nothing survives, treat it as no-pattern.
    proposed_topics = [
        {"label": t.label, "description": t.description}
        for t in verdict.new_topics
        if t.description and t.description.strip()
    ]

    if not verdict.has_pattern or not proposed_topics:
        return {
            "tool_log": tool_log,
            "results": [
                _coverage_gap_result("rejected", verdict.justification, [], None)
            ],
        }

    # Pass the ids of every low-confidence article this check pulled. Topic MS
    # reclassifies exactly these against the new topic on approve: those that
    # now match it lose the claude_fallback flag, the rest keep it. We send the
    # whole fetched cluster rather than Claude's supporting_article_ids because
    # article ids are not shown in the prompt (see _summarize_articles), so the
    # model's ids would be ungrounded — and reclassifying an article that
    # doesn't fit is a safe no-op (it simply stays flagged).
    article_ids = [a["id"] for a in articles if a.get("id")]
    result = await create_proposal(
        proposal_type="new_topic",
        topic_ids=[],
        proposed_topics=proposed_topics,
        justification=verdict.justification,
        article_ids=article_ids,
    )
    tool_log.append(
        {
            "tool": "create_proposal",
            "args": {"type": "new_topic"},
            "summary": f"proposal {result.get('id')} ({result.get('status')})",
        }
    )
    return {
        "tool_log": tool_log,
        "results": [
            _coverage_gap_result(
                "new_topic_proposed",
                verdict.justification,
                proposed_topics,
                result.get("id"),
            )
        ],
    }


# --------------------------------------------------------------------------- #
# Graph assembly
# --------------------------------------------------------------------------- #


def _build_merge_subgraph():
    g = StateGraph(MergeState)
    g.add_node("merge_check_history", merge_check_history)
    g.add_node("merge_skip", merge_skip)
    g.add_node("merge_sample", merge_sample)
    g.add_node("merge_reason", merge_reason)
    g.add_node("merge_propose", merge_propose)
    g.add_node("merge_reject", merge_reject)

    g.add_edge(START, "merge_check_history")
    g.add_conditional_edges(
        "merge_check_history",
        merge_after_history,
        ["merge_skip", "merge_sample"],
    )
    g.add_edge("merge_sample", "merge_reason")
    g.add_conditional_edges(
        "merge_reason",
        merge_after_reason,
        ["merge_propose", "merge_reject"],
    )
    g.add_edge("merge_skip", END)
    g.add_edge("merge_propose", END)
    g.add_edge("merge_reject", END)
    return g.compile()


def _build_split_subgraph():
    g = StateGraph(SplitState)
    g.add_node("split_coherence", split_coherence)
    g.add_node("split_skip", split_skip)
    g.add_node("split_sample", split_sample)
    g.add_node("split_reason", split_reason)
    g.add_node("split_propose", split_propose)
    g.add_node("split_reject", split_reject)

    g.add_edge(START, "split_coherence")
    g.add_conditional_edges(
        "split_coherence",
        split_after_coherence,
        ["split_skip", "split_sample"],
    )
    g.add_edge("split_sample", "split_reason")
    g.add_conditional_edges(
        "split_reason",
        split_after_reason,
        ["split_propose", "split_reject"],
    )
    g.add_edge("split_skip", END)
    g.add_edge("split_propose", END)
    g.add_edge("split_reject", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# Standalone single-check invokers (used by the independent heartbeat schedules)
# --------------------------------------------------------------------------- #
#
# The heartbeat schedules merge, split, and coverage-gap on their OWN cadences,
# so each needs to run in isolation — not the full combined pass. These reuse
# the already-compiled subgraphs; only the discovery+fan-out is done inline here
# instead of via the orchestrator's Send() routing.
#
# NO in-pass de-duplication here (no _dedupe_candidates). That guard existed to
# stop ONE shared pass from operating on the same topic via both merge and split
# in a single run. With independent schedules that overlap barely arises, and
# when it does, Topic MS's stale-input 409 guard + agent-ms's auto-reject-on-409
# already make it safe — occasionally wasteful, never dangerous.


async def run_merge_only() -> list[CandidateResult]:
    """Run just the merge discovery + subgraph, no split/coverage-gap."""
    similar = await get_similar(threshold=MERGE_SIMILARITY_THRESHOLD)
    subgraph = _build_merge_subgraph()
    results: list[CandidateResult] = []
    for pair in similar:
        state = await subgraph.ainvoke(
            {
                "topic_a": pair["topicA"],
                "topic_b": pair["topicB"],
                "similarity": pair.get("similarity"),
            }
        )
        results.extend(state.get("results", []))
    return results


async def run_split_only() -> list[CandidateResult]:
    """Run just the split discovery + subgraph, no merge/coverage-gap."""
    distribution = await get_distribution()
    split_ids = _split_candidates(distribution)
    subgraph = _build_split_subgraph()
    results: list[CandidateResult] = []
    for topic_id in split_ids:
        state = await subgraph.ainvoke(
            {
                "topic_id": topic_id,
                "article_count": distribution.get(topic_id, 0),
            }
        )
        results.extend(state.get("results", []))
    return results


async def run_coverage_gap_only(since: str | None = None) -> list[CandidateResult]:
    """Run just the coverage-gap check on its own.

    `since` scopes get_low_confidence_articles to rows since this check last
    ran (see coverage_gap_check) — the heartbeat passes its own
    lastCoverageGapCheckAt here; a manual/ad-hoc invocation leaves it unset
    and sees the full history, same as before.
    """
    state = await coverage_gap_check({"coverage_gap_since": since})
    return state.get("results", [])


def build_graph():
    """Compile the full orchestrator graph with its two subgraphs as nodes."""
    g = StateGraph(OrchestratorState)

    g.add_node("orchestrator", orchestrator)
    g.add_node("merge_subgraph", _build_merge_subgraph())
    g.add_node("split_subgraph", _build_split_subgraph())
    g.add_node("finalize", finalize)
    g.add_node("coverage_gap_check", coverage_gap_check)

    g.add_edge(START, "orchestrator")
    g.add_conditional_edges(
        "orchestrator",
        fan_out,
        ["merge_subgraph", "split_subgraph", "finalize"],
    )
    # Every subgraph invocation and the finalize node lead to the end.
    g.add_edge("merge_subgraph", END)
    g.add_edge("split_subgraph", END)
    g.add_edge("finalize", END)

    # Coverage-gap is an INDEPENDENT top-level branch: it runs every pass in
    # parallel with the orchestrator, NOT gated behind fan_out (that routing is
    # only for per-candidate merge/split work). Both start from START and reach
    # END independently; LangGraph merges their results/tool_log contributions
    # via the operator.add reducers, same as the Send()-fanned subgraphs.
    g.add_edge(START, "coverage_gap_check")
    g.add_edge("coverage_gap_check", END)

    return g.compile()
