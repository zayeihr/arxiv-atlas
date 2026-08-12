import logging
from datetime import datetime
from uuid import UUID

from bson.binary import Binary, UuidRepresentation
from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from app.models.Api import ApiResponse
from app.models.Proposal import Proposal, SourceTopic
from app.models.Topic import Topic
from app.services.embeddings import embed_text
from app.services.taxonomy_service import (
    assign_articles_to_topic,
    get_article_ids_for_topics,
    reclassify_articles,
    recompute_confidence_against_topic,
)
from app.utils.auth_util import get_protected_dependency

logger = logging.getLogger(__name__)

router = APIRouter()

# Approve/reject change the taxonomy (merge/split real topics and reclassify
# real articles), so they're gated like cold-start. Creating/listing
# proposals is not — Agent MS is a trusted internal caller writing its own
# working memory, not a public client.
PROTECTED = get_protected_dependency()


@router.post("/proposals")
async def create_proposal_endpoint(proposal: Proposal) -> ApiResponse[dict]:
    """Record a merge/split proposal from the propose_merge / propose_split tools.

    This is the agent's write side: a sub-agent decides two topics should
    merge (or one should split) and persists that decision here so a human
    (or an approval policy) can review it via GET /proposals before anything
    in the taxonomy actually changes.

    Server-populates `sourceTopics` — a snapshot of each topicId's current
    label/description — so a reviewer can see WHICH topics are affected without
    a live lookup (approve deletes those topics, so a lookup would fail for
    resolved proposals). Clients send only {type, topicIds, proposedTopics,
    justification}; anything they put in sourceTopics is overwritten here. A
    topicId with no matching topic gets an "(unknown)" placeholder rather than
    failing the whole request.
    """
    topics_by_id = {
        t.id: t for t in await Topic.find({"_id": {"$in": proposal.topicIds}}).to_list()
    }
    proposal.sourceTopics = [
        SourceTopic(id=tid, label=t.label, description=t.description)
        if (t := topics_by_id.get(tid)) is not None
        else SourceTopic(id=tid, label="(unknown)", description="")
        for tid in proposal.topicIds
    ]
    await proposal.insert()
    return ApiResponse(data={"id": str(proposal.id), "status": proposal.status})


@router.get("/proposals")
async def list_proposals_endpoint(
    status: str | None = None, topicIds: str | None = None
) -> ApiResponse[list[Proposal]]:
    """List/filter proposals — also the agent's check_merge_history mechanism.

    Before propose_merge suggests a pair again, it calls this with
    ?status=rejected&topicIds=<a>,<b> to check whether that exact pair was
    already rejected — rejected proposals are never deleted (see
    reject_proposal_endpoint), so this query is the agent's persistent memory
    of past decisions. topicIds is a comma-separated list of UUIDs and
    matches via $all (every id in the list must appear in a proposal's
    topicIds), not merely intersect.
    """
    query: dict = {}
    if status is not None:
        query["status"] = status
    if topicIds is not None:
        # We query via the RAW motor collection (below) for per-doc validation,
        # and that client has no uuidRepresentation configured, so it can't
        # BSON-encode native uuid.UUID objects — the $all match would 500.
        # Beanie stored these ids as Binary subtype 4 (standard), so encode the
        # incoming ids the same way; anything else silently matches nothing.
        ids = [
            Binary.from_uuid(UUID(i), UuidRepresentation.STANDARD)
            for i in topicIds.split(",")
            if i
        ]
        query["topicIds"] = {"$all": ids}

    # Validate per-document rather than Proposal.find(query).to_list(), which
    # validates the whole batch and 500s the entire endpoint if a single doc
    # fails. Legacy proposals written under the old schema (proposedLabels, no
    # proposedTopics) still live in the collection; skip + log those instead of
    # letting one stale record take down the list.
    collection = Proposal.get_motor_collection()
    proposals: list[Proposal] = []
    skipped = 0
    async for doc in collection.find(query):
        try:
            proposals.append(Proposal.model_validate(doc))
        except ValidationError:
            skipped += 1
            logger.warning(
                "Skipping proposal %s: does not match current schema",
                doc.get("_id"),
            )
    if skipped:
        logger.warning("Skipped %d proposal(s) that failed validation", skipped)
    return ApiResponse(data=proposals)


@router.post("/proposals/{proposal_id}/approve", dependencies=[PROTECTED])
async def approve_proposal_endpoint(proposal_id: UUID) -> ApiResponse[dict]:
    """Resolve a pending proposal by applying its merge/split to the taxonomy.

    Proposals resolve exactly once — 404s if this one isn't currently
    "pending" — so a double-click or retried request can't apply the same
    merge/split twice. The merge/split ordering below matters:

    - merge: create the merged topic FIRST, then delete the old topics, then
      reclassify their articles. If the old topics were deleted before
      reclassifying, that'd be fine too, but if we reclassified before
      deleting, classify_article's $vectorSearch would still see the old
      topics and could just re-match them — deleting first forces every
      former member onto something else (ideally the new merged topic).
    - split: fetch the original topic's current members FIRST (need that
      list before anything changes), create the new sub-topics, delete the
      original, THEN reclassify — same reasoning as merge: the original must
      be gone before reclassification runs, or split-out articles could
      re-match the topic they were just split out of.
    """
    proposal = await Proposal.get(proposal_id)
    if proposal is None or proposal.status != "pending":
        raise HTTPException(status_code=404, detail="No pending proposal with that id")

    # Stale-input guard: every input topic must still exist. A topic can be
    # named as an input by more than one pending merge; once the first is
    # approved it deletes that topic, so approving a second proposal that
    # references it would create its merged topic while the delete silently
    # no-ops on the already-gone input — a merge that nets 0 (or +topics)
    # instead of shrinking the taxonomy. Reject here before creating anything.
    existing_ids = {
        t.id for t in await Topic.find({"_id": {"$in": proposal.topicIds}}).to_list()
    }
    missing = [str(tid) for tid in proposal.topicIds if tid not in existing_ids]
    if missing:
        raise HTTPException(
            status_code=409,
            detail=(
                "Proposal references topics that no longer exist (already "
                f"merged/split or deleted): {missing}. Re-run discovery to get "
                "a fresh proposal."
            ),
        )

    if proposal.type == "merge":
        merged = proposal.proposedTopics[0]
        merged_topic = Topic(
            label=merged.label,
            description=merged.description,
            embedding=await embed_text(merged.description),
        )
        await merged_topic.insert()

        # A merge means "these are one topic now", so move their articles
        # straight onto the merged topic rather than vector-search
        # reclassifying (which could scatter them onto other topics and leave
        # the merged topic empty). This guarantees the taxonomy shrinks by
        # exactly len(topicIds) - 1. Then delete the now-empty old topics.
        moved = await assign_articles_to_topic(proposal.topicIds, merged_topic.id)
        await Topic.find({"_id": {"$in": proposal.topicIds}}).delete()

        # The move only rewrote topicId, so the moved articles still carry the
        # cosine they had against their old (now-deleted) topic. Refresh it
        # against the merged topic so the stored confidence isn't stale. (Does
        # not touch classifiedBy — see recompute_confidence_against_topic on why
        # the flag isn't re-gated here.)
        rescored = await recompute_confidence_against_topic(merged_topic)

        logger.info(
            f"Approved merge {proposal.id}: created '{merged.label}' "
            f"({merged_topic.id}), moved {moved} articles onto it, "
            f"rescored {rescored}"
        )
    elif proposal.type == "split":
        article_ids = await get_article_ids_for_topics(proposal.topicIds)

        for proposed in proposal.proposedTopics:
            sub_topic = Topic(
                label=proposed.label,
                description=proposed.description,
                embedding=await embed_text(proposed.description),
            )
            await sub_topic.insert()

        await Topic.find({"_id": {"$in": proposal.topicIds}}).delete()
        reclassified = await reclassify_articles(article_ids)

        logger.info(
            f"Approved split {proposal.id}: created {len(proposal.proposedTopics)} "
            f"sub-topics, reclassified {reclassified} articles"
        )
    else:  # new_topic
        # A coverage-gap proposal: create brand-new topics, touching no existing
        # topic or article (topicIds is empty). Reject an empty description with
        # a clean 422 before it reaches Bedrock — per JOURNEY.md Arc 3, an
        # empty-string embed is a raw ValidationException that already 500'd once.
        empty = [p.label for p in proposal.proposedTopics if not p.description.strip()]
        if empty:
            raise HTTPException(
                status_code=422,
                detail=(
                    "proposedTopics with empty description cannot be embedded: "
                    f"{empty}"
                ),
            )
        for proposed in proposal.proposedTopics:
            topic = Topic(
                label=proposed.label,
                description=proposed.description,
                embedding=await embed_text(proposed.description),
            )
            await topic.insert()

        # Reclassify the low-confidence articles that motivated this topic, now
        # that it exists. Runs AFTER the inserts so classify_article's
        # $vectorSearch can actually match the new topic. Each article that now
        # clears CONFIDENCE_THRESHOLD is re-stamped classifiedBy="vector_search"
        # (flag cleared); any that still don't fit fall to Claude and keep
        # claude_fallback. topicIds is empty for new_topic, so the article set
        # comes from the proposal's articleIds, not from get_article_ids_for_topics.
        # Guarded: an empty list means nothing to do — skip the collection call
        # so a proposal with no articleIds doesn't require the article DB.
        reclassified = (
            await reclassify_articles(proposal.articleIds)
            if proposal.articleIds
            else 0
        )

        logger.info(
            f"Approved new_topic {proposal.id}: created "
            f"{len(proposal.proposedTopics)} topic(s), reclassified "
            f"{reclassified} low-confidence article(s)"
        )

    proposal.status = "approved"
    proposal.modifiedAt = datetime.now()
    await proposal.save()
    return ApiResponse(data={"id": str(proposal.id), "status": proposal.status})


@router.post("/proposals/{proposal_id}/reject", dependencies=[PROTECTED])
async def reject_proposal_endpoint(proposal_id: UUID) -> ApiResponse[dict]:
    """Resolve a pending proposal by rejecting it, without touching the taxonomy.

    Same one-shot 404 rule as approve. Rejected proposals are never deleted —
    that's what makes GET /proposals?status=rejected&topicIds=... a real
    check_merge_history: an agent that would otherwise re-propose the same
    pair on every run can see it was already turned down.
    """
    proposal = await Proposal.get(proposal_id)
    if proposal is None or proposal.status != "pending":
        raise HTTPException(status_code=404, detail="No pending proposal with that id")

    proposal.status = "rejected"
    proposal.modifiedAt = datetime.now()
    await proposal.save()
    return ApiResponse(data={"id": str(proposal.id), "status": proposal.status})
