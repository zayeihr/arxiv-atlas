"""Entrypoint: build the graph, run one orchestrator pass, print a summary.

This is what a scheduler (Airflow, cron, a manual trigger) invokes. It does not
serve HTTP — it runs a single full taxonomy-maintenance pass and reports what
happened: pairs/topics evaluated, proposals created, and every skip with its
reason.
"""

import asyncio
import logging

from app.graph import build_graph
from app.state import OrchestratorState
from app.utils.logger_util import setup_logger

logger = logging.getLogger(__name__)


def _summarize(final_state: OrchestratorState) -> str:
    """Render a human-readable report of one pass.

    The coverage-gap check runs unconditionally every pass, so ``results`` is
    never truly empty anymore — it always carries exactly one ``coverage_gap``
    entry. "Healthy" therefore means no MERGE/SPLIT candidates, judged on the
    non-coverage-gap results; the coverage-gap outcome is reported separately
    every pass (even a "skipped, not enough articles" line is useful signal).
    """
    results = final_state.get("results", [])

    coverage = [r for r in results if r["kind"] == "coverage_gap"]
    candidates = [r for r in results if r["kind"] != "coverage_gap"]

    proposals = [r for r in candidates if r["proposal_id"]]
    skips = [r for r in candidates if r["decision"] == "skipped"]
    rejections = [r for r in candidates if r["decision"] == "rejected"]

    merges_eval = sum(1 for r in candidates if r["kind"] == "merge")
    splits_eval = sum(1 for r in candidates if r["kind"] == "split")

    lines = [
        "=" * 70,
        "Agent MS — taxonomy maintenance pass complete",
        "=" * 70,
    ]

    if not candidates:
        # No merge/split candidates at all — orchestrator set a healthy summary.
        lines.append(
            final_state.get("summary", "Taxonomy healthy: no merge/split candidates.")
        )
    else:
        lines.extend(
            [
                f"Candidates evaluated : {len(candidates)} "
                f"({merges_eval} merge pair(s), {splits_eval} split topic(s))",
                f"Proposals created    : {len(proposals)}",
                f"Skipped              : {len(skips)}",
                f"Rejected by Claude   : {len(rejections)}",
            ]
        )
    lines.append("-" * 70)

    if proposals:
        lines.append("PROPOSALS CREATED:")
        for r in proposals:
            new_topics = ", ".join(
                f"{t['label']} — {t['description']}" for t in r["proposed_topics"]
            )
            lines.append(
                f"  [{r['kind']}] {r['proposal_id']} "
                f"topics={r['topic_ids']}"
            )
            lines.append(f"       new topic(s): {new_topics}")
            lines.append(f"       reason: {r['justification']}")

    if skips:
        lines.append("SKIPS (no API call, no Claude call):")
        for r in skips:
            lines.append(f"  [{r['kind']}] topics={r['topic_ids']}")
            lines.append(f"       reason: {r['justification']}")

    if rejections:
        lines.append("REJECTED (Claude declined):")
        for r in rejections:
            lines.append(f"  [{r['kind']}] topics={r['topic_ids']}")
            lines.append(f"       reason: {r['justification']}")

    # The coverage-gap check is reported every pass, whatever its outcome.
    lines.append("-" * 70)
    lines.append("COVERAGE-GAP CHECK:")
    if not coverage:
        # Defensive: a coverage-gap-enabled graph always contributes one entry.
        lines.append("  (no coverage-gap result recorded)")
    for r in coverage:
        lines.append(f"  decision: {r['decision']}")
        if r["proposal_id"]:
            new_topics = ", ".join(
                f"{t['label']} — {t['description']}" for t in r["proposed_topics"]
            )
            lines.append(f"  proposal {r['proposal_id']} -> new topic(s): {new_topics}")
        lines.append(f"  reason: {r['justification']}")

    lines.append("=" * 70)
    return "\n".join(lines)


async def run_once() -> OrchestratorState:
    """Run one full orchestrator pass and return the final state."""
    graph = build_graph()
    logger.info("Starting taxonomy-maintenance pass")
    final_state = await graph.ainvoke({})
    logger.info("Pass complete")
    return final_state


def main() -> None:
    setup_logger()
    final_state = asyncio.run(run_once())
    print(_summarize(final_state))


if __name__ == "__main__":
    main()
