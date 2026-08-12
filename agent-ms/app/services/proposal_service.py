"""Approve or reject a proposal by forwarding to Topic MS.

Agent MS holds no taxonomy state. Approving a proposal is a single call to
Topic MS's approve endpoint, which is what actually writes the merge/split to
the topic DB (create the new topic[s], delete the old, reclassify articles).
Rejecting marks it rejected without touching the taxonomy.

Topic MS resolves a proposal exactly once: the endpoints 404 if the proposal
isn't currently "pending" (unknown id OR already approved/rejected — the two
are indistinguishable). We translate that 404 into a clean HTTPException so the
caller gets a 404, not the generic 400 the httpx error handler would emit.
"""

import logging

import httpx
from fastapi import HTTPException, status

from app.models.Proposal import ProposalResolution
from app.tools import approve_proposal, list_proposals, reject_proposal

logger = logging.getLogger(__name__)


async def list_for_review(status: str | None = None) -> list[dict]:
    """List proposals (optionally filtered by status) for a human to review."""
    logger.info("Listing proposals (status=%s)", status or "any")
    return await list_proposals(status)


async def _resolve(proposal_id: str, action: str) -> ProposalResolution:
    """Run approve/reject against Topic MS, mapping its one-shot 404."""
    fn = approve_proposal if action == "approve" else reject_proposal
    try:
        result = await fn(proposal_id)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == status.HTTP_404_NOT_FOUND:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Proposal {proposal_id} could not be {action}d: it does not "
                    f"exist or is no longer pending (already resolved)."
                ),
            ) from exc
        raise
    return ProposalResolution(id=result["id"], status=result["status"])


async def approve(proposal_id: str) -> ProposalResolution:
    """Approve a proposal — Topic MS applies the merge/split to the taxonomy."""
    logger.info("Approving proposal %s", proposal_id)
    return await _resolve(proposal_id, "approve")


async def reject(proposal_id: str) -> ProposalResolution:
    """Reject a proposal — Topic MS marks it rejected, taxonomy untouched."""
    logger.info("Rejecting proposal %s", proposal_id)
    return await _resolve(proposal_id, "reject")
