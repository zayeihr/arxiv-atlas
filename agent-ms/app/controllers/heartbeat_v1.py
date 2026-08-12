"""HTTP endpoint for driving the self-scheduling heartbeat from the dashboard.

    POST /v1/heartbeat -> run check_and_run() once, return the three per-check
                          result dicts (merge / split / coverage_gap order)

Unlike ``POST /v1/passes`` (which is fire-and-forget because a full pass makes
open-ended, "however many candidates exist" work), this runs SYNCHRONOUSLY:
most calls do nothing (nothing is due yet) and return instantly; when a check
IS due it's at most three checks' worth of bounded work. If this proves slow in
practice, the background+poll pattern in pass_service is the natural upgrade —
not needed now.
"""

from fastapi import APIRouter

from app.heartbeat import check_and_run
from app.models.Api import ApiResponse

router = APIRouter()


@router.post(
    "/heartbeat",
    summary="Run the self-scheduling heartbeat once",
)
async def run_heartbeat_endpoint() -> ApiResponse[list[dict]]:
    """Run one heartbeat tick and return each check's outcome.

    Each list entry is a per-check result dict (see app.heartbeat): whether the
    check ran or was skipped as not-due, the next-check timestamp, and — when it
    ran — the chosen interval, Claude's justification, and the candidate/proposal
    counts. Runs synchronously; see the module docstring for why.
    """
    results = await check_and_run()
    return ApiResponse(data=results)
