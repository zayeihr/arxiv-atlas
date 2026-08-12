import logging
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from app.configs.settings import get_settings
from app.models.Topic import Topic
from app.services.fallback import classify_with_claude

logger = logging.getLogger(__name__)

settings = get_settings()


@dataclass
class ClassificationResult:
    """How an article was classified, not just where it landed.

    Carries the decision method + score so the consumer can stamp provenance
    (classifiedBy/confidence) onto the article — needed to measure the
    vector_search-vs-claude_fallback escalation rate and to surface
    force-fit (claude_fallback) articles for taxonomy-gap review.
    """

    topic_id: str
    confidence: float | None  # the $vectorSearch score, or None if Claude decided
    method: Literal["vector_search", "claude_fallback"]


# Name of the Atlas Vector Search index on the "topics" collection.
# It auto-embeds the topic text with Voyage (voyage-4-large), so we pass a
# plain string as the query and Atlas embeds it for us — no client-side model.
_VECTOR_INDEX = "vector_index"
# The indexed text path we search against. "description" carries more signal
# than "label"; the index auto-embeds both, but a single query hits one path.
_VECTOR_PATH = "description"


async def _claude_fallback(summarized_text: str) -> ClassificationResult | None:
    """Run the Claude fallback and wrap its answer as a ClassificationResult.

    The Claude path has no cosine score, so confidence is always None and the
    method is claude_fallback. Returns None when Claude finds no fitting topic
    (article stays unclassified), mirroring classify_with_claude's own None.
    """
    topic_id = await classify_with_claude(summarized_text)
    if topic_id is None:
        return None
    return ClassificationResult(
        topic_id=topic_id, confidence=None, method="claude_fallback"
    )


async def classify_article(summarized_text: str) -> ClassificationResult | None:
    """Pick the topic whose description is most similar to the article summary.

    Runs an Atlas ``$vectorSearch`` against the auto-embedding topic index:
    Atlas embeds ``summarized_text`` and returns the nearest topics by cosine
    similarity. Returns a ``ClassificationResult`` (topic id + how it was
    decided) when a topic is found, otherwise ``None`` (article stays
    unclassified). A vector hit above ``CONFIDENCE_THRESHOLD`` is
    method="vector_search" with the real score; anything below falls through to
    Claude (method="claude_fallback", no score).
    """
    if not summarized_text:
        logger.warning("Empty summarized_text, cannot classify")
        return None

    pipeline = [
        {
            "$vectorSearch": {
                "index": _VECTOR_INDEX,
                "path": _VECTOR_PATH,
                # Auto-embedding index → hand it text, not a queryVector.
                "query": summarized_text,
                "numCandidates": 100,
                "limit": 1,
            }
        },
        {
            "$project": {
                "label": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    collection = Topic.get_motor_collection()
    results = await collection.aggregate(pipeline).to_list(length=1)

    if not results:
        logger.warning("Vector search returned no topics, falling back to Claude")
        return await _claude_fallback(summarized_text)

    best = results[0]
    score = best.get("score", 0.0)
    if score < settings.CONFIDENCE_THRESHOLD:
        logger.info(
            f"Best topic '{best.get('label')}' scored {score:.3f} "
            f"< threshold {settings.CONFIDENCE_THRESHOLD}, falling back to Claude"
        )
        return await _claude_fallback(summarized_text)

    # Raw Motor (no uuidRepresentation on the client) hands UUIDs back as
    # undecoded bytes, so normalise to the canonical "0118..." string form
    # that Article.topicId (str) expects.
    raw_id = best["_id"]
    topic_id = str(UUID(bytes=raw_id) if isinstance(raw_id, bytes) else raw_id)
    logger.info(
        f"Matched topic '{best.get('label')}' (id={topic_id}) at score {score:.3f}"
    )
    return ClassificationResult(
        topic_id=topic_id, confidence=float(score), method="vector_search"
    )
