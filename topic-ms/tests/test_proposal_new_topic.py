"""Tests for the "new_topic" proposal type — coverage-gap proposals that create
brand-new topics without merging/splitting anything existing.

Goes through the controller functions directly (Beanie against the mongomock
test DB). embed_text (Bedrock) is monkeypatched to a stub vector so approve
runs offline; new_topic never touches the article collection, so no
get_article_collection patching is needed here.
"""

import pytest
from fastapi import HTTPException

from app.controllers import proposal_v1
from app.controllers.proposal_v1 import (
    approve_proposal_endpoint,
    create_proposal_endpoint,
    reject_proposal_endpoint,
)
from app.models.Proposal import Proposal, ProposedTopic
from app.models.Topic import Topic


@pytest.fixture(autouse=True)
def _stub_embed(monkeypatch):
    """Stub embed_text so approve doesn't call Bedrock; returns a fixed vector."""

    async def _fake_embed(text: str):
        return [0.1] * 1536

    monkeypatch.setattr(proposal_v1, "embed_text", _fake_embed)


def _new_topic_proposal(proposed):
    return Proposal(
        type="new_topic",
        topicIds=[],  # nothing existing is involved
        proposedTopics=proposed,
        justification="cluster of low-confidence articles shares a real theme",
    )


# --- create ----------------------------------------------------------------


async def test_create_new_topic_empty_topicids_gives_empty_sourcetopics():
    """No topicIds -> sourceTopics naturally comes back empty, no lookup fails."""
    proposal = _new_topic_proposal(
        [ProposedTopic(label="Renewable Energy Policy", description="Coverage of X")]
    )
    resp = await create_proposal_endpoint(proposal)

    stored = await Proposal.get(resp.data["id"])
    assert stored.type == "new_topic"
    assert stored.topicIds == []
    assert stored.sourceTopics == []


# --- approve: happy path ---------------------------------------------------


async def test_approve_new_topic_creates_only_proposed_topics():
    """Approve creates exactly the proposedTopics, each with a real embedding,
    and touches no existing topic."""
    # Seed an unrelated existing topic to prove it's left alone.
    existing = Topic(label="Pre-existing", description="untouched", embedding=[0.5] * 4)
    await existing.insert()

    proposal = _new_topic_proposal(
        [
            ProposedTopic(label="Topic A", description="Coverage of A"),
            ProposedTopic(label="Topic B", description="Coverage of B"),
        ]
    )
    await proposal.insert()

    resp = await approve_proposal_endpoint(proposal.id)
    assert resp.data["status"] == "approved"

    all_topics = await Topic.find_all().to_list()
    labels = {t.label for t in all_topics}
    # existing topic still present, plus exactly the two new ones
    assert labels == {"Pre-existing", "Topic A", "Topic B"}

    # the new topics carry a real (stubbed) embedding
    for t in all_topics:
        if t.label in {"Topic A", "Topic B"}:
            assert t.embedding == [0.1] * 1536

    # existing topic untouched
    still = await Topic.get(existing.id)
    assert still.description == "untouched"
    assert still.embedding == [0.5] * 4


async def test_approve_new_topic_resolves_once():
    """Second approve 404s — proposal already resolved."""
    proposal = _new_topic_proposal(
        [ProposedTopic(label="Once", description="Coverage of once")]
    )
    await proposal.insert()

    await approve_proposal_endpoint(proposal.id)
    with pytest.raises(HTTPException) as exc:
        await approve_proposal_endpoint(proposal.id)
    assert exc.value.status_code == 404


# --- approve: empty-description guard (the Arc 3 bug class) -----------------


@pytest.mark.parametrize("bad_desc", ["", "   ", "\n\t"])
async def test_approve_new_topic_empty_description_422_creates_nothing(bad_desc):
    """A blank/whitespace description returns 422 and creates NO topic —
    proving the guard fires before reaching Bedrock (the live-500 bug class)."""
    proposal = _new_topic_proposal(
        [
            ProposedTopic(label="Good", description="Coverage of good"),
            ProposedTopic(label="Bad", description=bad_desc),
        ]
    )
    await proposal.insert()

    topics_before = len(await Topic.find_all().to_list())

    with pytest.raises(HTTPException) as exc:
        await approve_proposal_endpoint(proposal.id)
    assert exc.value.status_code == 422
    assert "Bad" in exc.value.detail

    # nothing created — not even the valid "Good" one (guard runs before the loop)
    assert len(await Topic.find_all().to_list()) == topics_before
    # proposal stays pending (not marked approved)
    still = await Proposal.get(proposal.id)
    assert still.status == "pending"


# --- reject: identical to merge/split --------------------------------------


async def test_reject_new_topic_flips_status_only():
    proposal = _new_topic_proposal(
        [ProposedTopic(label="Rejectme", description="Coverage of reject")]
    )
    await proposal.insert()
    topics_before = len(await Topic.find_all().to_list())

    resp = await reject_proposal_endpoint(proposal.id)
    assert resp.data["status"] == "rejected"

    stored = await Proposal.get(proposal.id)
    assert stored.status == "rejected"
    # no topics created by a reject
    assert len(await Topic.find_all().to_list()) == topics_before
