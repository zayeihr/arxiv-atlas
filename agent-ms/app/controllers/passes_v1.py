"""HTTP endpoints for triggering and polling taxonomy-maintenance passes.

    POST /v1/passes            -> start a pass, get a run_id back (202)
    GET  /v1/passes/{run_id}   -> poll that run's status and (once done) report

A pass makes many sequential Bedrock calls, so the POST does not block on it:
it returns immediately and the work continues in the background. Poll the GET
endpoint until ``status`` is "completed" or "failed".
"""

from fastapi import APIRouter, HTTPException, status

from app.models.Api import ApiResponse
from app.models.Pass import PassResult, TriggerPassResponse
from app.services.pass_service import get_pass, trigger_pass

router = APIRouter()


@router.post(
    "/passes",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger a taxonomy-maintenance pass",
)
async def trigger_pass_endpoint() -> ApiResponse[TriggerPassResponse]:
    """Start one full orchestrator pass in the background.

    Returns a ``run_id`` right away; the pass keeps running after this responds.
    Poll ``GET /v1/passes/{run_id}`` with the id to see progress and the report.
    """
    record = trigger_pass()
    return ApiResponse(
        data=TriggerPassResponse(run_id=record.run_id, status=record.status)
    )


@router.get(
    "/passes/{run_id}",
    summary="Get the status and result of a pass",
)
async def get_pass_endpoint(run_id: str) -> ApiResponse[PassResult]:
    """Return a run's current status; ``summary`` + ``results`` fill in once done.

    404 if the id is unknown (never triggered, or lost on a restart).
    """
    record = get_pass(run_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No pass found with run_id {run_id}",
        )
    return ApiResponse(data=record)
