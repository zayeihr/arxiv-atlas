"""Self-scheduling entrypoint: a cheap heartbeat that decides when to run checks.

This is meant to be invoked by an external cron / Windows Task Scheduler on a
short FIXED interval (e.g. every 15-30 min). It is NOT the checks themselves and
makes NO Claude reasoning calls of the taxonomy kind — it reads the shared
schedule from Topic MS and, for each of the three checks that is due, runs that
check in isolation and asks the agentic scheduler when it should next run.

Merge, split, and coverage-gap are scheduled INDEPENDENTLY: each has its own
next/last timestamp pair, its own standalone check-invoker, and its own
reasoning function that decides its next interval from its OWN signals. A burst
of merge work never drags the coverage-gap cadence with it.

This sits alongside the manual ``POST /v1/passes`` HTTP trigger, which is
unchanged — a human or dashboard can still fire a full combined pass at any
time. The heartbeat only adds automatic, per-check cadence.

``check_and_run`` RETURNS its outcome as structured data (rather than only
printing) so ``POST /v1/heartbeat`` can expose it and the dashboard can render
it. Each check contributes one dict::

    {
      "label": "merge" | "split" | "coverage_gap",
      "ran": bool,                        # False = skipped, not due yet
      "reason": str | None,               # set only when ran is False
      "next_check_at": str,               # always set (unchanged on skip)
      "interval_hours": float | None,     # set only when ran is True
      "justification": str | None,        # Claude's reasoning; ran is True only
      "candidates_evaluated": int | None, # set only when ran is True
      "proposals_created": int | None,    # set only when ran is True
    }

``main()`` prints from that same returned data, so the CLI output of
``python -m app.heartbeat`` is unchanged.
"""

import asyncio
from datetime import UTC, datetime, timedelta

from app.graph import run_coverage_gap_only, run_merge_only, run_split_only
from app.scheduling import (
    decide_next_coverage_gap_check,
    decide_next_merge_check,
    decide_next_split_check,
)
from app.state import CandidateResult
from app.tools import get_agent_schedule, set_agent_schedule
from app.utils.helpers import parse_utc
from app.utils.logger_util import setup_logger


async def _check_one(
    label: str,
    next_at: str | None,
    last_at: str | None,
    run_check_fn,  # e.g. run_merge_only
    decide_fn,  # e.g. decide_next_merge_check
    write_fields: dict,  # which two schedule fields to write back
) -> dict:
    """Run ONE check iff it is due, then reschedule just that check.

    The due decision is purely "now >= next_at (or next_at is null)". If not
    due, this returns without touching anything — the other two checks are
    unaffected. ``write_fields`` names the two ``set_agent_schedule`` kwargs
    (next/last) this check owns, so it only ever writes its own two fields.

    Returns a structured per-check result dict (see the module docstring) so an
    HTTP endpoint can expose it and the CLI can print from it. ``ran`` is False
    when the check was skipped as not-due, in which case only ``reason`` and the
    (unchanged) ``next_check_at`` are set; the interval/justification/count
    fields stay None.
    """
    now = datetime.now(UTC)
    if next_at is not None and now < parse_utc(next_at):
        return {
            "label": label,
            "ran": False,
            "reason": f"not due yet — next check at {next_at}",
            "next_check_at": next_at,
            "interval_hours": None,
            "justification": None,
            "candidates_evaluated": None,
            "proposals_created": None,
        }

    result: list[CandidateResult] = await run_check_fn()
    interval_hours, justification = await decide_fn(result, last_at)
    new_next = now + timedelta(hours=interval_hours)
    await set_agent_schedule(
        **{
            write_fields["next"]: new_next.isoformat(),
            write_fields["last"]: now.isoformat(),
        }
    )
    return {
        "label": label,
        "ran": True,
        "reason": None,
        "next_check_at": new_next.isoformat(),
        "interval_hours": interval_hours,
        "justification": justification,
        "candidates_evaluated": len(result),
        "proposals_created": sum(1 for r in result if r.get("proposal_id")),
    }


async def check_and_run() -> list[dict]:
    """For each of the three checks: run it if due, then reschedule it.

    The checks are independent — each reads its own next/last pair and writes
    back only its own two fields, so one being due (or not) has no bearing on
    the others. Returns one per-check result dict per check, in merge / split /
    coverage_gap order.
    """
    schedule = await get_agent_schedule()

    return [
        await _check_one(
            "merge",
            schedule.get("nextMergeCheckAt"),
            schedule.get("lastMergeCheckAt"),
            run_merge_only,
            decide_next_merge_check,
            {"next": "next_merge_check_at", "last": "last_merge_check_at"},
        ),
        await _check_one(
            "split",
            schedule.get("nextSplitCheckAt"),
            schedule.get("lastSplitCheckAt"),
            run_split_only,
            decide_next_split_check,
            {"next": "next_split_check_at", "last": "last_split_check_at"},
        ),
        await _check_one(
            "coverage_gap",
            schedule.get("nextCoverageGapCheckAt"),
            schedule.get("lastCoverageGapCheckAt"),
            lambda: run_coverage_gap_only(since=schedule.get("lastCoverageGapCheckAt")),
            decide_next_coverage_gap_check,
            {
                "next": "next_coverage_gap_check_at",
                "last": "last_coverage_gap_check_at",
            },
        ),
    ]


def _print_results(results: list[dict]) -> None:
    """Print the same lines the heartbeat printed inline before, from the
    returned per-check data — so `python -m app.heartbeat` shows what it always
    did."""
    for r in results:
        label = r["label"]
        if not r["ran"]:
            print(f"{label}: {r['reason']}")
            continue
        print(f"{label}: ran. {r['justification']}")
        print(
            f"{label}: next check in {r['interval_hours']:.1f}h ({r['next_check_at']})"
        )


def main() -> None:
    setup_logger()
    results = asyncio.run(check_and_run())
    _print_results(results)


if __name__ == "__main__":
    main()
