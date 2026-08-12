"""Agentic self-scheduling: Claude decides when each check should next run.

This replaces the old fixed heuristic (``_compute_next_interval_hours``). Merge,
split, and coverage-gap each schedule themselves INDEPENDENTLY — one reasoning
function per check — so a burst of merge work never drags the coverage-gap
cadence along with it (and vice versa). Each function:

    1. gathers ONLY its own signals (proposal-review behaviour for its own
       proposal type, plus the relevant current snapshot) — never the other
       checks' signals, which is the whole point of scheduling them apart;
    2. asks Claude for a *range* of hours to wait, citing those signals; and
    3. post-processes the verdict defensively — Claude is not trusted blindly
       (same instinct as the empty-description guard in app.graph): the range is
       clamped into the hard [MIN, MAX] bounds, an inverted range is swapped, a
       value is sampled uniformly from it (the mildly-stochastic part), and the
       sample is clamped once more before it is ever returned.

SCOPE: reasons over proposal review behaviour (approval rate, time-to-review,
pending backlog) and current snapshots (similarity candidates, distribution,
low-confidence volume). It does NOT reason over historical pass outcomes — pass
history is still in-memory only (pass_service._runs, lost on restart), so there
is nothing durable to reason over yet. That is a follow-up once Mongo
persistence exists, not part of this change.

Claude is reached through app.graph._get_llm (the same Bedrock client the
reasoning nodes use). Tools are imported into this module's namespace so tests
can patch them here, matching the app.graph convention.
"""

import logging
import random

from pydantic import BaseModel, Field

from app.configs.constants import (
    MERGE_SIMILARITY_THRESHOLD,
    SCHEDULE_MAX_INTERVAL_HOURS,
    SCHEDULE_MIN_INTERVAL_HOURS,
)
from app.graph import _get_llm
from app.state import CandidateResult
from app.tools import (
    get_distribution,
    get_low_confidence_articles,
    get_similar,
    list_proposals,
)
from app.utils.helpers import parse_utc

logger = logging.getLogger(__name__)


class SchedulingDecision(BaseModel):
    """Claude's proposed range of hours to wait before the next check."""

    min_hours: float = Field(
        description="Lower bound of a reasonable range to wait before "
        "checking again, given the signals below."
    )
    max_hours: float = Field(
        description="Upper bound of that range. Must be >= min_hours."
    )
    justification: str = Field(
        description="One or two sentences citing the SPECIFIC signals "
        "that drove this range — not a generic restatement."
    )


# --------------------------------------------------------------------------- #
# Signal gathering
# --------------------------------------------------------------------------- #


async def _low_confidence_count_since(last_run_at: str | None) -> int:
    """How many low-confidence articles arrived since this check last ran.

    None (this check has never run) means no prior reference point, so volume
    can't be judged yet — return 0. Kept from the old heuristic scheduler; it
    still feeds the coverage-gap scheduler as one of its raw signals.
    """
    if last_run_at is None:
        return 0
    articles = await get_low_confidence_articles(since=last_run_at)
    return len(articles)


def _proposal_review_stats(proposals: list[dict], proposal_type: str) -> dict:
    """Review behaviour for ONE proposal type, computed client-side.

    GET /proposals has no server-side type filter, so we fetch all and filter to
    ``proposal_type`` here (do NOT blend types — each scheduler reasons over its
    own kind only). Returns counts by status plus the average reviewer
    time-to-decision (modifiedAt - createdAt) in hours over RESOLVED proposals,
    or None when none are resolved yet.
    """
    filtered = [p for p in proposals if p.get("type") == proposal_type]
    approved = sum(1 for p in filtered if p.get("status") == "approved")
    rejected = sum(1 for p in filtered if p.get("status") == "rejected")
    pending = sum(1 for p in filtered if p.get("status") == "pending")

    review_hours: list[float] = []
    for p in filtered:
        if p.get("status") in ("approved", "rejected"):
            created, modified = p.get("createdAt"), p.get("modifiedAt")
            if created and modified:
                delta = parse_utc(modified) - parse_utc(created)
                review_hours.append(delta.total_seconds() / 3600)
    avg_review_hours = sum(review_hours) / len(review_hours) if review_hours else None
    return {
        "type": proposal_type,
        "approved": approved,
        "rejected": rejected,
        "pending": pending,
        "avg_review_hours": avg_review_hours,
    }


def _summarize_distribution(distribution: dict) -> str:
    """Compact the raw {topic_id: count} dict — which can be hundreds of
    entries — into a few numbers the prompt can point at: total topic count,
    the largest topic's count, and the combined count of the 5 largest.

    The "unclassified" bucket is not a real topic, so it is excluded.
    """
    counts = [c for tid, c in distribution.items() if tid != "unclassified"]
    if not counts:
        return "0 topics"
    ordered = sorted(counts, reverse=True)
    largest = ordered[0]
    top5 = sum(ordered[:5])
    return (
        f"{len(ordered)} topics; largest topic holds {largest} articles; "
        f"the 5 largest hold {top5} articles combined"
    )


def _fmt_avg_hours(avg_review_hours: float | None) -> str:
    """Render the average review time for the prompt (None -> explicit n/a)."""
    if avg_review_hours is None:
        return "n/a (no resolved proposals yet)"
    return f"{avg_review_hours:.1f} hours"


# --------------------------------------------------------------------------- #
# Defensive post-processing of Claude's verdict
# --------------------------------------------------------------------------- #


def _sample_interval(decision: SchedulingDecision) -> float:
    """Turn a (possibly untrustworthy) verdict into a safe interval in hours.

    Do not trust the model blindly:
      1. clamp BOTH bounds into [MIN, MAX] first;
      2. if the clamped min ends up above the clamped max (inverted or
         degenerate range), swap them;
      3. sample uniformly from [lo, hi] — the mildly-stochastic part; a
         degenerate lo == hi is fine, uniform(a, a) just returns a;
      4. clamp the SAMPLED value into the hard bounds again as defense in depth
         before it is ever written anywhere.
    """
    lo = max(
        SCHEDULE_MIN_INTERVAL_HOURS,
        min(SCHEDULE_MAX_INTERVAL_HOURS, decision.min_hours),
    )
    hi = max(
        SCHEDULE_MIN_INTERVAL_HOURS,
        min(SCHEDULE_MAX_INTERVAL_HOURS, decision.max_hours),
    )
    if lo > hi:
        lo, hi = hi, lo
    sampled = random.uniform(lo, hi)
    return max(SCHEDULE_MIN_INTERVAL_HOURS, min(SCHEDULE_MAX_INTERVAL_HOURS, sampled))


async def _decide(prompt: str) -> tuple[float, str]:
    """Shared tail: ask Claude for a range, sample+clamp it, return
    ``(interval_hours, justification)``."""
    llm = _get_llm().with_structured_output(SchedulingDecision)
    decision: SchedulingDecision = await llm.ainvoke(prompt)
    interval_hours = _sample_interval(decision)
    return interval_hours, decision.justification


# --------------------------------------------------------------------------- #
# One reasoning function per check
# --------------------------------------------------------------------------- #

_BOUNDS_NOTE = (
    f"Whatever range you give, the wait is hard-clamped to "
    f"[{SCHEDULE_MIN_INTERVAL_HOURS}, {SCHEDULE_MAX_INTERVAL_HOURS}] hours."
)


async def decide_next_merge_check(
    result: list[CandidateResult], last_at: str | None
) -> tuple[float, str]:
    """Decide how long to wait before the next MERGE check.

    Signals (merge only): current merge-candidate pair count, merge proposal
    approval/rejection/pending counts, reviewer time-to-decision, and how many
    merge proposals this check just created.
    """
    proposals = await list_proposals()
    stats = _proposal_review_stats(proposals, "merge")
    candidate_pairs = len(await get_similar(threshold=MERGE_SIMILARITY_THRESHOLD))
    created_this_run = sum(1 for r in result if r.get("proposal_id"))

    prompt = (
        "You schedule the MERGE check of a topic taxonomy: how many hours to "
        "wait before looking for near-duplicate topics to merge again. Give a "
        "range [min_hours, max_hours]. More outstanding merge work or a "
        "fast-moving reviewer -> check sooner; nothing to merge and a stale "
        f"pending backlog nobody reviews -> wait longer. {_BOUNDS_NOTE}\n\n"
        "MERGE signals:\n"
        f"- candidate pairs above the similarity threshold right now: {candidate_pairs}\n"
        f"- merge proposals approved (all time): {stats['approved']}\n"
        f"- merge proposals rejected (all time): {stats['rejected']}\n"
        f"- merge proposals still pending review: {stats['pending']}\n"
        f"- average reviewer time-to-decision on resolved merge proposals: "
        f"{_fmt_avg_hours(stats['avg_review_hours'])}\n"
        f"- merge proposals this check just created: {created_this_run}\n"
    )
    return await _decide(prompt)


async def decide_next_split_check(
    result: list[CandidateResult], last_at: str | None
) -> tuple[float, str]:
    """Decide how long to wait before the next SPLIT check.

    Signals (split only): split proposal approval/rejection/pending counts and
    reviewer time-to-decision, plus a compact summary of the current topic-size
    distribution (large, sprawling topics are what splits act on).
    """
    proposals = await list_proposals()
    stats = _proposal_review_stats(proposals, "split")
    distribution_summary = _summarize_distribution(await get_distribution())
    created_this_run = sum(1 for r in result if r.get("proposal_id"))

    prompt = (
        "You schedule the SPLIT check of a topic taxonomy: how many hours to "
        "wait before looking for oversized, incoherent topics to split again. "
        "Give a range [min_hours, max_hours]. A few very large topics or a "
        "fast-moving reviewer -> check sooner; a small, balanced distribution "
        f"and a stale pending backlog -> wait longer. {_BOUNDS_NOTE}\n\n"
        "SPLIT signals:\n"
        f"- current topic-size distribution: {distribution_summary}\n"
        f"- split proposals approved (all time): {stats['approved']}\n"
        f"- split proposals rejected (all time): {stats['rejected']}\n"
        f"- split proposals still pending review: {stats['pending']}\n"
        f"- average reviewer time-to-decision on resolved split proposals: "
        f"{_fmt_avg_hours(stats['avg_review_hours'])}\n"
        f"- split proposals this check just created: {created_this_run}\n"
    )
    return await _decide(prompt)


async def decide_next_coverage_gap_check(
    result: list[CandidateResult], last_at: str | None
) -> tuple[float, str]:
    """Decide how long to wait before the next COVERAGE-GAP check.

    Signals (coverage-gap only): new_topic proposal approval/rejection/pending
    counts and reviewer time-to-decision, plus how many low-confidence articles
    have arrived since THIS check last ran (its own ``lastCoverageGapCheckAt``).
    """
    proposals = await list_proposals()
    stats = _proposal_review_stats(proposals, "new_topic")
    low_confidence_since = await _low_confidence_count_since(last_at)
    created_this_run = sum(1 for r in result if r.get("proposal_id"))

    prompt = (
        "You schedule the COVERAGE-GAP check of a topic taxonomy: how many "
        "hours to wait before checking whether low-confidence (force-fit) "
        "articles reveal a missing topic. Give a range [min_hours, max_hours]. "
        "Low-confidence articles piling up fast since the last check -> a real "
        "emerging-topic pattern may be forming, check sooner; a trickle, and a "
        f"stale pending backlog -> wait longer. {_BOUNDS_NOTE}\n\n"
        "COVERAGE-GAP signals:\n"
        f"- low-confidence articles that arrived since this check last ran: "
        f"{low_confidence_since}\n"
        f"- new-topic proposals approved (all time): {stats['approved']}\n"
        f"- new-topic proposals rejected (all time): {stats['rejected']}\n"
        f"- new-topic proposals still pending review: {stats['pending']}\n"
        f"- average reviewer time-to-decision on resolved new-topic proposals: "
        f"{_fmt_avg_hours(stats['avg_review_hours'])}\n"
        f"- new-topic proposals this check just created: {created_this_run}\n"
    )
    return await _decide(prompt)
