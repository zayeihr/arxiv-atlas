"""Persist Cohere embeddings onto Topic/Article documents in Mongo.

Distinct from the Atlas autoEmbed (Voyage) index that powers live
$vectorSearch classification — this stores the raw vector Bedrock returns so
it can be reused directly (clustering, and later topic merge/split agents)
without recomputing or relying on Atlas ever handing the number back.
"""

import logging
from typing import Literal

from motor.motor_asyncio import AsyncIOMotorCollection
from pymongo import UpdateOne

from app.configs.database import get_article_collection
from app.models.Topic import Topic
from app.services.embeddings import BATCH_SIZE, embed_texts

logger = logging.getLogger(__name__)

_TEXT_FIELD = {"topic": "description", "article": "summarizedText"}


async def embed_missing(
    collection: AsyncIOMotorCollection, docs: list[dict], text_field: str
) -> int:
    """Embed any docs missing an `embedding`, persisting each back to Mongo.

    Embeds and writes one Bedrock batch (BATCH_SIZE docs) at a time, so a
    crash mid-run loses at most the in-flight batch — already-written docs
    keep their `embedding` and a rerun only re-embeds what's left missing.

    Mutates `docs` in place, adding `embedding` to the ones that were missing
    it. Returns how many were newly embedded. Docs that already carry an
    `embedding` (e.g. re-fetched on a later run) are left untouched.
    """
    missing = [d for d in docs if not d.get("embedding")]
    if not missing:
        return 0

    for start in range(0, len(missing), BATCH_SIZE):
        chunk = missing[start : start + BATCH_SIZE]
        vectors = await embed_texts([d[text_field] for d in chunk])
        ops = []
        for doc, vector in zip(chunk, vectors, strict=True):
            doc["embedding"] = vector
            ops.append(UpdateOne({"_id": doc["_id"]}, {"$set": {"embedding": vector}}))
        # One round trip per batch instead of one per doc.
        await collection.bulk_write(ops, ordered=False)
        logger.info(
            f"[embed_store] persisted {min(start + BATCH_SIZE, len(missing))}"
            f"/{len(missing)}"
        )
    return len(missing)


async def embed_and_store(
    target: Literal["topic", "article"], limit: int | None = None
) -> dict:
    """Backfill embeddings onto topic/article docs that don't have one yet.

    `target` picks the collection and text field (topic.description or
    article.summarizedText). `limit` caps how many to embed this call; omit
    for all. Safe to call repeatedly — only docs missing `embedding` are
    touched. Returns {"target": ..., "embedded": N}.
    """
    text_field = _TEXT_FIELD[target]
    collection = (
        Topic.get_motor_collection() if target == "topic" else get_article_collection()
    )

    match = {text_field: {"$exists": True, "$ne": ""}, "embedding": {"$exists": False}}
    projection = {"_id": 1, text_field: 1}
    cursor = collection.find(match, projection=projection)
    if limit is not None:
        cursor = cursor.limit(limit)
    docs: list[dict] = [d async for d in cursor]

    embedded = await embed_missing(collection, docs, text_field)
    logger.info(f"[embed_store] {target}: embedded {embedded}/{len(docs)} fetched")
    return {"target": target, "embedded": embedded}
