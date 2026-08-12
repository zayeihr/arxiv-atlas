"""HTTP endpoints for resolving proposals created by a maintenance pass.

    POST /v1/proposals/{proposal_id}/approve  -> apply the merge/split
    POST /v1/proposals/{proposal_id}/reject   -> decline it

A pass only ever *proposes* merges/splits; nothing changes the taxonomy until a
human approves. Approving forwards to Topic MS, which performs the actual write
to the topic DB (create new topic[s], delete old, reclassify). One merge/split
endpoint each is enough — Topic MS resolves based on the proposal's stored type.
"""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status

from app.models.Api import ApiResponse
from app.models.Batch import BatchApproveRequest, BatchResult
from app.models.Proposal import ProposalResolution
from app.services.batch_service import get_batch, start_batch
from app.services.proposal_service import approve, list_for_review, reject

router = APIRouter()


@router.get(
    "/proposals",
    summary="List proposals for review (filter by status)",
)
async def list_proposals_endpoint(
    status: Literal["pending", "approved", "rejected"] | None = Query(
        default=None,
        description="Filter by status; omit to list all. Use 'pending' to review.",
    ),
) -> ApiResponse[list[dict]]:
    """List proposals so a reviewer can see each proposed merge/split.

    Each item includes the proposal id, type, the existing topicIds, the new
    proposedTopics (label + description), and the justification — everything
    needed to decide, then approve/reject that id individually.
    """
    return ApiResponse(data=await list_for_review(status))


@router.post(
    "/proposals/{proposal_id}/approve",
    summary="Approve a proposal (applies the merge/split to the taxonomy)",
)
async def approve_proposal_endpoint(
    proposal_id: str,
) -> ApiResponse[ProposalResolution]:
    """Approve a pending merge/split proposal.

    Forwards to Topic MS, which writes the change to the topic DB. 404 if the
    proposal doesn't exist or is no longer pending (one-shot resolution).
    """
    return ApiResponse(data=await approve(proposal_id))


@router.post(
    "/proposals/{proposal_id}/reject",
    summary="Reject a proposal (taxonomy left unchanged)",
)
async def reject_proposal_endpoint(
    proposal_id: str,
) -> ApiResponse[ProposalResolution]:
    """Reject a pending proposal. The taxonomy is not touched.

    404 if the proposal doesn't exist or is no longer pending.
    """
    return ApiResponse(data=await reject(proposal_id))


@router.post(
    "/proposals/batch-approve",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Approve many proposals in the background",
)
async def batch_approve_endpoint(
    request: BatchApproveRequest,
) -> ApiResponse[BatchResult]:
    """Submit a set of proposal ids to approve sequentially in the background.

    Returns a ``batch_id`` immediately; approvals continue after this responds.
    Poll ``GET /v1/proposals/batch/{batch_id}`` for per-proposal status. A failed
    proposal doesn't stop the batch and is retained (retry it individually).
    """
    if not request.proposal_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="proposal_ids must not be empty.",
        )
    return ApiResponse(data=start_batch(request.proposal_ids))


@router.get(
    "/proposals/batch/{batch_id}",
    summary="Get the status of an approval batch",
)
async def get_batch_endpoint(batch_id: str) -> ApiResponse[BatchResult]:
    """Return per-proposal status for a batch. 404 if the batch id is unknown."""
    record = get_batch(batch_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No batch found with batch_id {batch_id}",
        )
    return ApiResponse(data=record)
