"""Tests for classification provenance: the ClassificationResult shape, the
low-confidence articles query, and provenance stamping on reclassify.

The article-collection helpers (get_low_confidence_articles, reclassify_articles)
read through get_article_collection() — the raw Motor client init_db() wires to
real Mongo, absent under the mongomock test DB. We monkeypatch it to a mongomock
collection so these run in-memory like the rest of the suite.
"""

from datetime import datetime

import pytest
from mongomock_motor import AsyncMongoMockClient

from app.services import classifier, taxonomy_service
from app.services.classifier import ClassificationResult


@pytest.fixture
def mock_article_collection(monkeypatch):
    """Point get_article_collection() at an in-memory mongomock collection."""
    collection = AsyncMongoMockClient()["test_db"]["articles"]
    monkeypatch.setattr(taxonomy_service, "get_article_collection", lambda: collection)
    return collection


# --- ClassificationResult shape (classify_article) ------------------------


async def test_classify_article_vector_search_result(monkeypatch):
    """A confident vector hit -> method=vector_search with the real score."""

    class _FakeCursor:
        async def to_list(self, length):
            return [{"_id": "0118d3d0-0000-0000-0000-000000000001", "score": 0.9}]

    class _FakeCollection:
        def aggregate(self, pipeline):
            return _FakeCursor()

    monkeypatch.setattr(
        classifier.Topic,
        "get_motor_collection",
        staticmethod(lambda: _FakeCollection()),
    )

    result = await classifier.classify_article("some article text")
    assert isinstance(result, ClassificationResult)
    assert result.method == "vector_search"
    assert result.confidence == pytest.approx(0.9)
    assert result.topic_id == "0118d3d0-0000-0000-0000-000000000001"


async def test_classify_article_falls_back_to_claude(monkeypatch):
    """Below-threshold vector hit -> claude_fallback, confidence None."""

    class _FakeCursor:
        async def to_list(self, length):
            return [{"_id": "0118d3d0-0000-0000-0000-000000000002", "score": 0.10}]

    class _FakeCollection:
        def aggregate(self, pipeline):
            return _FakeCursor()

    monkeypatch.setattr(
        classifier.Topic,
        "get_motor_collection",
        staticmethod(lambda: _FakeCollection()),
    )

    async def _fake_claude(text):
        return "0118d3d0-0000-0000-0000-0000000000ff"

    monkeypatch.setattr(classifier, "classify_with_claude", _fake_claude)

    result = await classifier.classify_article("some article text")
    assert result.method == "claude_fallback"
    assert result.confidence is None
    assert result.topic_id == "0118d3d0-0000-0000-0000-0000000000ff"


async def test_classify_article_empty_text_returns_none():
    assert await classifier.classify_article("") is None


async def test_classify_article_claude_finds_nothing(monkeypatch):
    """Claude returning None (no fitting topic) -> classify_article None."""

    class _FakeCursor:
        async def to_list(self, length):
            return []

    class _FakeCollection:
        def aggregate(self, pipeline):
            return _FakeCursor()

    monkeypatch.setattr(
        classifier.Topic,
        "get_motor_collection",
        staticmethod(lambda: _FakeCollection()),
    )

    async def _fake_claude(text):
        return None

    monkeypatch.setattr(classifier, "classify_with_claude", _fake_claude)

    assert await classifier.classify_article("text") is None


# --- get_low_confidence_articles ------------------------------------------


async def _seed(collection, docs):
    for d in docs:
        await collection.insert_one(d)


async def test_low_confidence_returns_only_claude_fallback(mock_article_collection):
    topic = "0118d3d0-0000-0000-0000-00000000aaaa"
    await _seed(
        mock_article_collection,
        [
            {
                "_id": "0118d3d0-0000-0000-0000-000000000010",
                "title": "forced fit",
                "summarizedText": "x" * 3000,
                "topicId": topic,
                "classifiedBy": "claude_fallback",
                "classifiedAt": datetime(2026, 7, 1),
            },
            {
                "_id": "0118d3d0-0000-0000-0000-000000000011",
                "title": "confident",
                "summarizedText": "short",
                "topicId": topic,
                "classifiedBy": "vector_search",
                "classifiedAt": datetime(2026, 7, 1),
            },
        ],
    )

    rows = await taxonomy_service.get_low_confidence_articles(None)
    assert len(rows) == 1
    row = rows[0]
    assert row["title"] == "forced fit"
    assert row["topicId"] == topic  # so caller sees what it was force-fit into
    assert len(row["summarizedText"]) == 1500  # truncated for prompt budget


async def test_low_confidence_since_filter(mock_article_collection):
    await _seed(
        mock_article_collection,
        [
            {
                "_id": "0118d3d0-0000-0000-0000-000000000020",
                "title": "old",
                "summarizedText": "s",
                "topicId": None,
                "classifiedBy": "claude_fallback",
                "classifiedAt": datetime(2026, 1, 1),
            },
            {
                "_id": "0118d3d0-0000-0000-0000-000000000021",
                "title": "recent",
                "summarizedText": "s",
                "topicId": None,
                "classifiedBy": "claude_fallback",
                "classifiedAt": datetime(2026, 7, 20),
            },
        ],
    )

    rows = await taxonomy_service.get_low_confidence_articles(datetime(2026, 6, 1))
    assert [r["title"] for r in rows] == ["recent"]


async def test_low_confidence_empty_when_none_forced(mock_article_collection):
    await _seed(
        mock_article_collection,
        [
            {
                "_id": "0118d3d0-0000-0000-0000-000000000030",
                "title": "confident",
                "summarizedText": "s",
                "topicId": "0118d3d0-0000-0000-0000-00000000bbbb",
                "classifiedBy": "vector_search",
                "classifiedAt": datetime(2026, 7, 1),
            }
        ],
    )
    assert await taxonomy_service.get_low_confidence_articles(None) == []


async def test_low_confidence_warns_over_500_rows(mock_article_collection, caplog):
    docs = [
        {
            "_id": f"0118d3d0-0000-0000-0000-{i:012d}",
            "title": f"a{i}",
            "summarizedText": "s",
            "topicId": None,
            "classifiedBy": "claude_fallback",
            "classifiedAt": datetime(2026, 7, 1),
        }
        for i in range(501)
    ]
    await _seed(mock_article_collection, docs)

    with caplog.at_level("WARNING"):
        rows = await taxonomy_service.get_low_confidence_articles(None)

    assert len(rows) == 501  # no hard cap
    assert any("(>500)" in r.message for r in caplog.records)
