"""Tests for the RabbitMQ article consumer.

classify_article and get_article_collection are mocked at the point
article_consumer imports them (Python binds the name at import time, so
patching the original module doesn't affect the consumer's own reference).

Uses a minimal hand-rolled fake collection rather than mongomock: mongomock
cannot encode a raw uuid.UUID value at all (its only supported representation
explicitly refuses to — "cannot encode native uuid.UUID with
UuidRepresentation.UNSPECIFIED" — and a custom representation raises
"Mongomock does not handle custom uuid_representation yet"). The real
production code correctly relies on a proper Motor client's UUID codec,
which is a real-MongoDB concern this fake sidesteps entirely — this test is
about whether handle_article_message calls update_one correctly, not about
re-testing Mongo's own UUID handling.
"""

import json
from uuid import UUID

import pytest

from app.consumers import article_consumer
from app.services.classifier import ClassificationResult

ARTICLE_ID = "0118d3d0-0000-0000-0000-0000000000f1"

PAYLOAD = {
    "id": ARTICLE_ID,
    "title": "Breaking News",
    "summarizedText": "Something happened.",
}


class _Result:
    def __init__(self, matched_count: int, modified_count: int):
        self.matched_count = matched_count
        self.modified_count = modified_count


class _FakeArticleCollection:
    """In-memory stand-in for get_article_collection(), keyed by UUID."""

    def __init__(self, docs: dict[UUID, dict] | None = None):
        self._docs = docs or {}

    async def update_one(self, filter: dict, update: dict) -> _Result:
        article_id = filter["_id"]
        if article_id not in self._docs:
            return _Result(matched_count=0, modified_count=0)
        before = dict(self._docs[article_id])
        self._docs[article_id].update(update["$set"])
        changed = before != self._docs[article_id]
        return _Result(matched_count=1, modified_count=1 if changed else 0)

    async def find_one(self, filter: dict) -> dict | None:
        return self._docs.get(filter["_id"])


async def test_handle_article_message_stamps_topic_and_provenance(monkeypatch):
    """A confident classification stamps topicId + full provenance in one write."""
    collection = _FakeArticleCollection({UUID(ARTICLE_ID): {"title": "Breaking News"}})
    monkeypatch.setattr(article_consumer, "get_article_collection", lambda: collection)

    async def _fake_classify(text):
        return ClassificationResult(
            topic_id="0118d3d0-0000-0000-0000-00000000aaaa",
            confidence=0.91,
            method="vector_search",
        )

    monkeypatch.setattr(article_consumer, "classify_article", _fake_classify)

    await article_consumer.handle_article_message(json.dumps(PAYLOAD).encode())

    doc = await collection.find_one({"_id": UUID(ARTICLE_ID)})
    assert str(doc["topicId"]) == "0118d3d0-0000-0000-0000-00000000aaaa"
    assert doc["classifiedBy"] == "vector_search"
    assert doc["confidence"] == 0.91
    assert doc["classifiedAt"] is not None


async def test_handle_article_message_no_confident_topic_leaves_article_untouched(
    monkeypatch,
):
    """classify_article returning None means no topic fits — no write happens."""
    collection = _FakeArticleCollection({UUID(ARTICLE_ID): {"title": "Breaking News"}})
    monkeypatch.setattr(article_consumer, "get_article_collection", lambda: collection)

    async def _fake_classify(text):
        return None

    monkeypatch.setattr(article_consumer, "classify_article", _fake_classify)

    await article_consumer.handle_article_message(json.dumps(PAYLOAD).encode())

    doc = await collection.find_one({"_id": UUID(ARTICLE_ID)})
    assert "topicId" not in doc


async def test_handle_article_message_article_not_found_does_not_raise(monkeypatch):
    """The article doesn't exist in internArticleDB — warn and move on, don't crash."""
    collection = _FakeArticleCollection()  # empty, no matching _id
    monkeypatch.setattr(article_consumer, "get_article_collection", lambda: collection)

    async def _fake_classify(text):
        return ClassificationResult(
            topic_id="0118d3d0-0000-0000-0000-00000000aaaa",
            confidence=0.9,
            method="vector_search",
        )

    monkeypatch.setattr(article_consumer, "classify_article", _fake_classify)

    await article_consumer.handle_article_message(
        json.dumps(PAYLOAD).encode()
    )  # no raise


async def test_handle_article_message_rejects_malformed_payload():
    with pytest.raises(KeyError):
        await article_consumer.handle_article_message(
            json.dumps({"id": ARTICLE_ID, "title": "no summarizedText"}).encode()
        )


async def test_handle_article_message_rejects_invalid_json():
    with pytest.raises(json.JSONDecodeError):
        await article_consumer.handle_article_message(b"not json")
