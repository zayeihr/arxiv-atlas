"""Response schema for resolving (approve/reject) a proposal.

Agent MS does not resolve proposals itself — it forwards to Topic MS, which
applies the merge/split to the taxonomy (the actual DB write) on approve, or
marks the proposal rejected without touching the taxonomy on reject.
"""

from typing import Literal

from pydantic import BaseModel

ResolvedStatus = Literal["approved", "rejected"]


class ProposalResolution(BaseModel):
    """The outcome Topic MS returns after resolving a proposal."""

    id: str
    status: ResolvedStatus
