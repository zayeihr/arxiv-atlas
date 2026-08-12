"""Shared read/mutation logic for the Agent MS taxonomy-maintenance contract.

Backs the /topics/distribution, /topics/similar, /topics/{id}/sample,
/topics/{id}/coherence read endpoints and the merge/split resolution that
POST /proposals/{id}/approve runs. Centralized here (rather than inline in
the controllers) because both topic_v1.py and proposal_v1.py need the same
UUID-decode and cosine-similarity building blocks.
"""

import logging
from datetime import datetime
from uuid import UUID

import numpy as np

from app.configs.database import get_article_collection
from app.configs.settings import get_settings
from app.models.Topic import Topic
from app.services.classifier import classify_article

logger = logging.getLogger(__name__)

settings = get_settings()


def _decode_uuid(value) -> UUID:
    """Normalise a raw Motor aggregation _id/group-key to a real UUID.

    Same fix as classifier.py: collections without a UUID codec configured on
    their client (Topic's, here) hand back undecoded BSON Binary (a bytes
    subclass) instead of a UUID instance.
    """
    return UUID(bytes=value) if isinstance(value, bytes) else value


def _cosine_sim_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity for a stack of vectors, via one matmul.

    Avoids an O(n^2) Python loop of individual dot products — normalise once,
    then a single vectors @ vectors.T gives every pair's similarity at once.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / norms
    return normalized @ normalized.T


async def get_topic_distribution() -> dict:
    """Article count per topicId, for the orchestrator's split-candidate gate.

    A $group over the articles collection, reconciled against the CURRENT
    topics collection: articles can retain a stale topicId (e.g. from a prior
    cold-start's taxonomy that has since been wiped and rebuilt with new
    UUIDs) that no longer exists in internTopicDB. Without this check those
    orphaned ids would each show up as their own phantom "topic" — bucketing
    them under "unclassified" instead keeps the distribution reflecting
    present state. Articles with no topicId (None) bucket the same way.
    get_article_collection() is configured with a standard UUID codec, so
    topicId group keys already come back as real UUID objects (unlike
    Topic's own motor collection, which doesn't have a codec set) —
    _decode_uuid is still applied defensively in case that ever changes.
    """
    current_ids = {t.id for t in await Topic.find_all().to_list()}

    collection = get_article_collection()
    pipeline = [{"$group": {"_id": "$topicId", "count": {"$sum": 1}}}]

    distribution: dict[str, int] = {}
    async for doc in collection.aggregate(pipeline):
        key = doc["_id"]
        topic_id = None if key is None else _decode_uuid(key)
        bucket = "unclassified" if topic_id not in current_ids else str(topic_id)
        distribution[bucket] = distribution.get(bucket, 0) + doc["count"]
    return distribution


async def get_all_topics() -> list[dict]:
    """The full taxonomy list with each topic's live article count, for the
    operator "browse topics" view.

    articleCount is the same number /topics/distribution reports: a single
    $group over the articles collection keyed by topicId, joined against the
    current topics. Topics with no articles yet come back with articleCount 0
    (the $group never emits a bucket for them). Stale/None topicIds on articles
    are simply not matched to any current topic and drop out here — this list
    is the taxonomy, not the "unclassified" bucket /distribution surfaces.
    Sorted by label ascending; empty list when there are no topics.
    """
    topics = await Topic.find_all().to_list()

    collection = get_article_collection()
    pipeline = [{"$group": {"_id": "$topicId", "count": {"$sum": 1}}}]
    counts: dict[UUID, int] = {}
    async for doc in collection.aggregate(pipeline):
        key = doc["_id"]
        if key is None:
            continue
        counts[_decode_uuid(key)] = doc["count"]

    result = [
        {
            "id": str(t.id),
            "label": t.label,
            "description": t.description,
            "articleCount": counts.get(t.id, 0),
        }
        for t in topics
    ]
    result.sort(key=lambda t: t["label"])
    return result


async def get_topic_articles(topic_id: UUID, limit: int, offset: int) -> dict:
    """One topic's full article set, paginated, for the browse-topics detail view.

    Distinct from get_topic_sample: that returns a random truncated sample for
    LLM prompt budget, this returns the real paginated set for display — so
    summarizedText is returned in full, and `total` (the topic's full article
    count) is included for the pager UI. An unknown topic_id simply matches no
    articles: items is empty and total is 0 (no 404, consistent with
    get_topic_sample). Sorted newest-first by classifiedAt so the most recently
    classified articles surface first; articles are skipped/limited server-side.
    """
    collection = get_article_collection()
    total = await collection.count_documents({"topicId": topic_id})

    projection = {
        "_id": 1,
        "title": 1,
        "translatedTitle": 1,
        "summarizedText": 1,
        "confidence": 1,
        "classifiedBy": 1,
    }
    cursor = (
        collection.find({"topicId": topic_id}, projection)
        .sort("classifiedAt", -1)
        .skip(offset)
        .limit(limit)
    )
    items = [
        {
            "id": str(a["_id"]),
            # title is the original-language headline (often CJK);
            # translatedTitle is the English one, for an English operator UI.
            "title": a.get("title", ""),
            "translatedTitle": a.get("translatedTitle", ""),
            "summarizedText": a.get("summarizedText") or "",
            "confidence": a.get("confidence"),
            "classifiedBy": a.get("classifiedBy"),
        }
        async for a in cursor
    ]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


async def get_similar_topics(threshold: float) -> list[dict]:
    """Topic pairs whose embeddings are more similar than `threshold`.

    Topics carry their own `embedding` field (set on create/import — see
    embedding_store.py), so this reads it back via a plain projection rather
    than going through Atlas's autoEmbed $vectorSearch index: autoEmbed never
    hands the raw vector back, and a $vectorSearch self-join per topic would
    mean one aggregation per topic instead of one query total.
    """
    collection = Topic.get_motor_collection()
    projection = {"label": 1, "description": 1, "embedding": 1}
    cursor = collection.find({"embedding": {"$exists": True}}, projection)
    topics = [doc async for doc in cursor]
    for t in topics:
        t["_id"] = _decode_uuid(t["_id"])

    if len(topics) < 2:
        return []

    vectors = np.array([t["embedding"] for t in topics], dtype=np.float32)
    sim_matrix = _cosine_sim_matrix(vectors)

    pairs: list[dict] = []
    n = len(topics)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold:
                topic_a, topic_b = topics[i], topics[j]
                ref_a = {
                    "id": str(topic_a["_id"]),
                    "label": topic_a["label"],
                    "description": topic_a.get("description", ""),
                }
                ref_b = {
                    "id": str(topic_b["_id"]),
                    "label": topic_b["label"],
                    "description": topic_b.get("description", ""),
                }
                pairs.append(
                    {"topicA": ref_a, "topicB": ref_b, "similarity": round(score, 4)}
                )
    pairs.sort(key=lambda p: -p["similarity"])
    return pairs


async def get_topic_sample(topic_id: UUID, n: int) -> list[dict]:
    """Random sample of `n` articles belonging to `topic_id`.

    Feeds propose_merge/propose_split's LLM prompts real article content, so
    summarizedText is truncated to ~1500 chars (prompt budget, not a UI
    concern) rather than returned in full.
    """
    collection = get_article_collection()
    pipeline = [
        {"$match": {"topicId": topic_id}},
        {"$sample": {"size": n}},
        {"$project": {"_id": 1, "title": 1, "summarizedText": 1}},
    ]
    articles = [doc async for doc in collection.aggregate(pipeline)]
    return [
        {
            "id": str(a["_id"]),
            "title": a.get("title", ""),
            "summarizedText": (a.get("summarizedText") or "")[:1500],
        }
        for a in articles
    ]


async def get_low_confidence_articles(since: datetime | None) -> list[dict]:
    """Articles the classifier had to force-fit via the Claude fallback.

    A claude_fallback article is one $vectorSearch wasn't confident about, so
    Claude picked the nearest existing topic even when nothing really fit.
    Surfacing these lets an agent check whether a cluster of them represents a
    topic the taxonomy is missing. topicId is returned so the caller can see
    what each article was force-fit INTO. summarizedText is truncated to ~1500
    chars for prompt budget, same as get_topic_sample.

    `since` (classifiedAt >= since) scopes to recent fallbacks; omit for all.
    Callers should pass `since` in steady state — a warning is logged if more
    than 500 rows come back, since fetching the whole history every time is a
    misuse, not a hard cap.
    """
    collection = get_article_collection()
    match: dict = {"classifiedBy": "claude_fallback"}
    if since is not None:
        match["classifiedAt"] = {"$gte": since}

    projection = {"_id": 1, "title": 1, "summarizedText": 1, "topicId": 1}
    cursor = collection.find(match, projection)
    articles = [doc async for doc in cursor]

    if len(articles) > 500:
        logger.warning(
            "get_low_confidence_articles returned %d rows (>500) — pass `since` "
            "to scope to recent fallbacks instead of the whole history",
            len(articles),
        )

    return [
        {
            "id": str(a["_id"]),
            "title": a.get("title", ""),
            "summarizedText": (a.get("summarizedText") or "")[:1500],
            # topicId comes back as a real UUID (article collection has the
            # standard codec) but decode defensively, like elsewhere here.
            "topicId": (str(_decode_uuid(a["topicId"])) if a.get("topicId") else None),
        }
        for a in articles
    ]


async def _sample_coherence_once(topic_id: UUID, sample: int) -> float | None:
    """One random draw of up to `sample` embedded articles; their mean pairwise
    cosine similarity, or None if fewer than 2 came back to compare."""
    collection = get_article_collection()
    pipeline = [
        {"$match": {"topicId": topic_id, "embedding": {"$exists": True}}},
        {"$sample": {"size": sample}},
        {"$project": {"embedding": 1}},
    ]
    docs = [doc async for doc in collection.aggregate(pipeline)]
    if len(docs) < 2:
        return None

    vectors = np.array([d["embedding"] for d in docs], dtype=np.float32)
    sim_matrix = _cosine_sim_matrix(vectors)
    n = len(docs)
    upper_triangle = sim_matrix[np.triu_indices(n, k=1)]
    return float(upper_triangle.mean())


async def get_topic_coherence(topic_id: UUID, sample: int) -> float | None:
    """Average pairwise cosine similarity among a sample of a topic's articles.

    Gate 2 for propose_split: a topic must be both large (Gate 1, handled by
    the agent) AND incoherent (this score < 0.55) before sub-clustering it
    into smaller topics runs. Reuses the same stored `embedding` field as
    get_similar_topics — read what's persisted, don't compute embeddings
    on-the-fly here — so articles without one yet are excluded from the
    sample rather than embedded inline.

    A single random draw of `sample` articles is noisy for topics with many
    more embedded articles than that — right where Gate 2 needs a trustworthy
    read, since a big topic is exactly the case this gate exists to catch.
    Past COHERENCE_MULTI_SAMPLE_THRESHOLD embedded articles, take
    COHERENCE_SAMPLE_ROUNDS independent draws instead and average their
    scores, cutting variance roughly by sqrt(rounds) instead of relying on
    whichever random 50 happened to come back. Returns None if the topic has
    fewer than 2 embedded articles (nothing to compare pairwise).
    """
    total_embedded = await get_article_collection().count_documents(
        {"topicId": topic_id, "embedding": {"$exists": True}}
    )
    if total_embedded < 2:
        return None

    rounds = (
        settings.COHERENCE_SAMPLE_ROUNDS
        if total_embedded > settings.COHERENCE_MULTI_SAMPLE_THRESHOLD
        else 1
    )
    scores = [await _sample_coherence_once(topic_id, sample) for _ in range(rounds)]
    scores = [s for s in scores if s is not None]
    return sum(scores) / len(scores) if scores else None


async def reclassify_articles(article_ids: list[UUID]) -> int:
    """Re-run vector-search classification for a batch of articles by id.

    Used after a merge/split changes the taxonomy: each article's old
    topicId may no longer be valid (its topic was just deleted), so this
    looks up the article's summarizedText and calls classify_article() again
    — the same live-traffic classifier — to land it on whichever topic (new
    or pre-existing) now fits best. Must run AFTER the stale topic(s) are
    deleted, or classify_article's $vectorSearch could still match the topic
    that's about to disappear. Returns how many articles were updated.
    """
    collection = get_article_collection()
    updated = 0
    for article_id in article_ids:
        doc = await collection.find_one({"_id": article_id}, {"summarizedText": 1})
        if not doc or not doc.get("summarizedText"):
            continue
        result = await classify_article(doc["summarizedText"])
        if result is None:
            # No confident topic: clear topicId (same as before) and leave the
            # provenance fields untouched — there's no classification to stamp.
            await collection.update_one(
                {"_id": article_id}, {"$set": {"topicId": None}}
            )
        else:
            await collection.update_one(
                {"_id": article_id},
                {
                    "$set": {
                        "topicId": UUID(result.topic_id),
                        "classifiedBy": result.method,
                        "confidence": result.confidence,
                        "classifiedAt": datetime.now(),
                    }
                },
            )
        updated += 1
    return updated


async def recompute_confidence_against_topic(target_topic: Topic) -> int:
    """Refresh the stored cosine of articles just moved onto `target_topic`.

    Called right after assign_articles_to_topic during a merge: those articles
    keep whatever `confidence` they had against their OLD (now-deleted) topic,
    which is stale. This recomputes each one's cosine against the merged
    topic's embedding and re-stamps confidence + classifiedAt so the number
    reflects the topic the article actually sits on now.

    METRIC CAVEAT: this cosine is over the Cohere embed-v4 vectors persisted on
    both docs (article.embedding / Topic.embedding), whereas live classification
    stores the Atlas $vectorSearch (Voyage) score. The two live on different
    scales, so a merged article's refreshed confidence is not directly
    comparable to a freshly-classified article's — and CONFIDENCE_THRESHOLD
    (tuned for Voyage) is deliberately NOT applied here to flip classifiedBy.
    Merge membership is definitional (a human approved "these are one topic"),
    not confidence-gated, so classifiedBy is left untouched.

    Articles missing an embedding are skipped (no vector to compare). Returns
    how many articles had their confidence refreshed.
    """
    if target_topic.embedding is None:
        return 0

    collection = get_article_collection()
    target_vec = np.array(target_topic.embedding, dtype=np.float32)
    target_norm = np.linalg.norm(target_vec)
    if target_norm == 0:
        return 0

    projection = {"_id": 1, "embedding": 1}
    cursor = collection.find(
        {"topicId": target_topic.id, "embedding": {"$exists": True}}, projection
    )
    refreshed = 0
    async for doc in cursor:
        vec = np.array(doc["embedding"], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            continue
        cosine = float(np.dot(vec, target_vec) / (norm * target_norm))
        await collection.update_one(
            {"_id": doc["_id"]},
            {"$set": {"confidence": cosine, "classifiedAt": datetime.now()}},
        )
        refreshed += 1
    return refreshed


async def assign_articles_to_topic(
    source_topic_ids: list[UUID], target_topic_id: UUID
) -> int:
    """Move every article on `source_topic_ids` onto `target_topic_id`.

    The merge case: a merge means "these topics are one topic now", so their
    articles belong on the new merged topic by definition — no need to
    re-classify. Reclassifying instead (vector search over all topics) let
    articles scatter onto other nearby topics, sometimes leaving the freshly
    created merged topic with zero articles: an empty topic that inflates the
    count and never shows in /distribution. Direct reassignment guarantees the
    merged topic actually holds its members and the taxonomy shrinks by
    exactly len(source_topic_ids) - 1. Returns how many articles were moved.
    """
    collection = get_article_collection()
    result = await collection.update_many(
        {"topicId": {"$in": source_topic_ids}},
        {"$set": {"topicId": target_topic_id}},
    )
    return result.modified_count


async def get_article_ids_for_topics(topic_ids: list[UUID]) -> list[UUID]:
    """All article ids currently pointing at any of `topic_ids`.

    Used to snapshot a topic's membership before a merge/split deletes the
    topic doc(s) — querying by topicId works whether or not the Topic
    document itself still exists.
    """
    collection = get_article_collection()
    cursor = collection.find({"topicId": {"$in": topic_ids}}, {"_id": 1})
    return [doc["_id"] async for doc in cursor]
