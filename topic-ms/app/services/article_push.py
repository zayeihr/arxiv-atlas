"""Push articles from internArticleDB onto q.articles-for-topic.

A test harness: reads real articles and publishes them to the same queue the
Article MS would, so the full pipeline (consume -> classify -> stamp topicId)
runs end-to-end against real data. Not part of normal production flow.
"""

import json
import logging

from app.configs.database import get_article_collection
from app.configs.rabbitmq import publish_article_message
from app.consumers.article_consumer import begin_batch

logger = logging.getLogger(__name__)


async def push_articles_to_rabbitmq(limit: int | None = None) -> dict:
    """Publish articles to the queue for classification.

    Sends each as {id, title, summarizedText} — the shape the consumer expects.
    limit caps how many (None = all with a summary). Returns how many were sent.
    """
    collection = get_article_collection()
    query = {"summarizedText": {"$exists": True, "$ne": ""}}

    # Tell the consumer how many to expect so it can announce batch completion.
    total = await collection.count_documents(query)
    expected = min(total, limit) if limit is not None else total
    begin_batch(expected)

    cursor = collection.find(
        query, projection={"_id": 1, "title": 1, "summarizedText": 1}
    )
    if limit is not None:
        cursor = cursor.limit(limit)

    published = 0
    async for doc in cursor:
        body = json.dumps(
            {
                "id": str(doc["_id"]),
                "title": doc.get("title", ""),
                "summarizedText": doc["summarizedText"],
            }
        ).encode()
        await publish_article_message(body)
        published += 1
        if published % 100 == 0:
            logger.info(f"[push] published {published} articles")

    logger.info(f"[push] published {published} articles to the queue")
    return {"published": published}
