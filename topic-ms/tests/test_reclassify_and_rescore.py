"""Tests for the approve-time article maintenance paths added alongside
new_topic reclassification and merge cosine-refresh.

Covers taxonomy_service.reclassify_articles (used by split + new_topic) and
recompute_confidence_against_topic (used by merge).

Uses a minimal hand-rolled fake collection rather than mongomock, for the same
reason as test_article_consumer: mongomock cannot encode a native uuid.UUID at
all, and both functions query/write UUID-keyed docs. Production relies on a
real Motor client's UUID codec; these tests care whether the functions call
update_one / find correctly, not about re-testing Mongo's UUID handling.
"""

from uuid import UUID

import pytest

from app.models.Topic import Topic
from app.services import taxonomy_service


class _Result:
    def __init__(self, matched_count: int, modified_count: int):
        self.matched_count = matched_count
        self.modified_count = modified_count


class _ClsResult:
    """Stand-in for classifier.ClassificationResult."""

    def __init__(self, topic_id, confidence, method):
        self.topic_id = topic_id
        self.confidence = confidence
        self.method = method


class _FakeCursor:
    """Async-iterable over pre-filtered docs, like a Motor find() cursor."""

    def __init__(self, docs):
        self._docs = docs

    def __aiter__(self):
        async def _gen():
            for d in self._docs:
                yield d

        return _gen()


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

    async def find_one(self, filter: dict, projection: dict | None = None) -> dict | None:
        doc = self._docs.get(filter["_id"])
        return dict(doc) if doc is not None else None

    def find(self, query: dict, projection: dict | None = None) -> _FakeCursor:
        # Supports the recompute query: {"topicId": <id>, "embedding": {"$exists": True}}
        wanted_topic = query.get("topicId")
        needs_embedding = "embedding" in query
        matched = []
        for _id, doc in self._docs.items():
            if wanted_topic is not None and doc.get("topicId") != wanted_topic:
                continue
            if needs_embedding and "embedding" not in doc:
                continue
            matched.append({"_id": _id, **doc})
        return _FakeCursor(matched)


@pytest.fixture
def fake_collection(monkeypatch):
    def _factory(docs=None):
        collection = _FakeArticleCollection(docs)
        monkeypatch.setattr(
            taxonomy_service, "get_article_collection", lambda: collection
        )
        return collection

    return _factory


# --- reclassify_articles (new_topic / split) -------------------------------


async def test_reclassify_clears_flag_when_new_topic_fits(fake_collection, monkeypatch):
    """An article that now matches a topic via vector_search is re-stamped
    classifiedBy=vector_search — the low-confidence flag is cleared."""
    article_id = UUID("0118d3d0-0000-0000-0000-000000000100")
    new_topic_id = "0118d3d0-0000-0000-0000-0000000000aa"
    collection = fake_collection(
        {
            article_id: {
                "summarizedText": "text about the emerging theme",
                "topicId": UUID("0118d3d0-0000-0000-0000-0000000000ff"),
                "classifiedBy": "claude_fallback",
                "confidence": None,
            }
        }
    )

    async def _fake_classify(text):
        return _ClsResult(topic_id=new_topic_id, confidence=0.91, method="vector_search")

    monkeypatch.setattr(taxonomy_service, "classify_article", _fake_classify)

    updated = await taxonomy_service.reclassify_articles([article_id])
    assert updated == 1

    doc = collection._docs[article_id]
    assert doc["classifiedBy"] == "vector_search"  # flag cleared
    assert doc["confidence"] == 0.91
    assert doc["topicId"] == UUID(new_topic_id)


async def test_reclassify_keeps_flag_when_still_forced(fake_collection, monkeypatch):
    """If the article STILL only fits via Claude, it stays claude_fallback."""
    article_id = UUID("0118d3d0-0000-0000-0000-000000000101")
    collection = fake_collection(
        {
            article_id: {
                "summarizedText": "unrelated noise",
                "topicId": UUID("0118d3d0-0000-0000-0000-0000000000ff"),
                "classifiedBy": "claude_fallback",
                "confidence": None,
            }
        }
    )

    async def _fake_classify(text):
        return _ClsResult(
            topic_id="0118d3d0-0000-0000-0000-0000000000bb",
            confidence=None,
            method="claude_fallback",
        )

    monkeypatch.setattr(taxonomy_service, "classify_article", _fake_classify)

    updated = await taxonomy_service.reclassify_articles([article_id])
    assert updated == 1
    assert collection._docs[article_id]["classifiedBy"] == "claude_fallback"  # stays


async def test_reclassify_clears_topicid_when_nothing_fits(fake_collection, monkeypatch):
    """classify_article returning None clears topicId, leaves provenance alone."""
    article_id = UUID("0118d3d0-0000-0000-0000-000000000102")
    collection = fake_collection(
        {
            article_id: {
                "summarizedText": "noise",
                "topicId": UUID("0118d3d0-0000-0000-0000-0000000000ff"),
                "classifiedBy": "claude_fallback",
            }
        }
    )

    async def _fake_classify(text):
        return None

    monkeypatch.setattr(taxonomy_service, "classify_article", _fake_classify)

    updated = await taxonomy_service.reclassify_articles([article_id])
    assert updated == 1
    assert collection._docs[article_id]["topicId"] is None


# --- recompute_confidence_against_topic (merge) ----------------------------


async def test_merge_rescore_refreshes_confidence(fake_collection):
    """Articles on the merged topic get their cosine recomputed against it,
    replacing the stale score from their old (deleted) topic."""
    topic_id = UUID("0118d3d0-0000-0000-0000-0000000000cc")
    aligned_id = UUID("0118d3d0-0000-0000-0000-000000000200")
    orthogonal_id = UUID("0118d3d0-0000-0000-0000-000000000201")
    collection = fake_collection(
        {
            aligned_id: {  # identical vector -> cosine 1.0
                "topicId": topic_id,
                "embedding": [1.0, 0.0, 0.0],
                "confidence": 0.42,  # stale
                "classifiedBy": "vector_search",
            },
            orthogonal_id: {  # orthogonal -> cosine 0.0
                "topicId": topic_id,
                "embedding": [0.0, 1.0, 0.0],
                "confidence": 0.42,
                "classifiedBy": "vector_search",
            },
        }
    )
    merged = Topic(
        id=topic_id, label="Merged", description="d", embedding=[1.0, 0.0, 0.0]
    )

    refreshed = await taxonomy_service.recompute_confidence_against_topic(merged)
    assert refreshed == 2
    assert collection._docs[aligned_id]["confidence"] == pytest.approx(1.0)
    assert collection._docs[orthogonal_id]["confidence"] == pytest.approx(0.0)
    # classifiedBy is intentionally NOT re-gated on merge
    assert collection._docs[aligned_id]["classifiedBy"] == "vector_search"


async def test_merge_rescore_skips_articles_without_embedding(fake_collection):
    """An article with no embedding can't be scored — excluded, untouched."""
    topic_id = UUID("0118d3d0-0000-0000-0000-0000000000dd")
    no_emb_id = UUID("0118d3d0-0000-0000-0000-000000000300")
    collection = fake_collection(
        {no_emb_id: {"topicId": topic_id, "confidence": 0.42}}  # no embedding
    )
    merged = Topic(id=topic_id, label="M", description="d", embedding=[1.0, 0.0, 0.0])

    refreshed = await taxonomy_service.recompute_confidence_against_topic(merged)
    assert refreshed == 0
    assert collection._docs[no_emb_id]["confidence"] == 0.42  # untouched


async def test_merge_rescore_no_topic_embedding_is_noop(fake_collection):
    """A merged topic with no embedding yields nothing to compare against."""
    fake_collection({})
    merged = Topic(
        id=UUID("0118d3d0-0000-0000-0000-0000000000ee"),
        label="M",
        description="d",
        embedding=None,
    )
    assert await taxonomy_service.recompute_confidence_against_topic(merged) == 0
