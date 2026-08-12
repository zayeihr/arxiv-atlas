import json
import logging

import aio_pika
from aio_pika.abc import AbstractRobustConnection

from urllib.parse import urlsplit

from app.configs.constants import RABBITMQ_ARTICLE_QUEUE, RABBITMQ_URL
from app.consumers.article_consumer import handle_article_message, record_failure

logger = logging.getLogger(__name__)

_connection: AbstractRobustConnection | None = None
_publish_channel = None


async def init_consumer() -> None:
    """Open a robust connection to RabbitMQ and start consuming the article queue.

    A robust connection auto-reconnects on network drops, so the consumer keeps
    running across broker restarts.
    """
    global _connection

    # Log host + vhost only — RABBITMQ_URL embeds the password in userinfo, and
    # this line lands in pod logs on every (re)start.
    parts = urlsplit(RABBITMQ_URL)
    logger.info(f"Connecting to RabbitMQ at {parts.hostname}:{parts.port}{parts.path}")
    _connection = await aio_pika.connect_robust(RABBITMQ_URL)

    channel = await _connection.channel()
    # Only dispatch a new message once the previous one is acked.
    await channel.set_qos(prefetch_count=1)

    # The queue is declared elsewhere; just reference the existing one.
    queue = await channel.get_queue(RABBITMQ_ARTICLE_QUEUE)
    await queue.consume(_on_message)
    logger.info(f"Consuming from queue '{RABBITMQ_ARTICLE_QUEUE}'")


async def _on_message(message: aio_pika.abc.AbstractIncomingMessage) -> None:
    """Handle one message, deciding its fate based on how it failed.

    - success            → ack (message done, removed from the queue)
    - malformed payload  → reject without requeue → dead-lettered to
                           q.articles-for-topic.error (retrying can't fix bad data)
    - transient failure  → requeue once for a retry; if it already failed once
                           (redelivered), dead-letter it so it can't loop forever
    """
    try:
        await handle_article_message(message.body)
        await message.ack()
    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"Malformed message, dead-lettering: {e}")
        record_failure()
        await message.reject(requeue=False)
    except Exception as e:
        if message.redelivered:
            logger.error(f"Message failed again, dead-lettering: {e}")
            record_failure()
            await message.reject(requeue=False)
        else:
            # First failure: retry once. Not counted as failed yet — if the
            # retry also fails it comes back here as redelivered and counts then.
            logger.warning(f"Transient failure, requeuing once for retry: {e}")
            await message.reject(requeue=True)


async def publish_article_message(body: bytes) -> None:
    """Publish one message to the article queue via the default exchange.

    Reuses ONE shared publish channel (opening a channel per message hits
    RabbitMQ's channel_max limit after a couple hundred publishes). Routing key
    = queue name delivers straight to q.articles-for-topic.
    """
    global _publish_channel
    if _connection is None:
        raise RuntimeError("init_consumer() must run before publishing")

    if _publish_channel is None or _publish_channel.is_closed:
        _publish_channel = await _connection.channel()

    await _publish_channel.default_exchange.publish(
        aio_pika.Message(
            body=body,
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        ),
        routing_key=RABBITMQ_ARTICLE_QUEUE,
    )


async def close_consumer() -> None:
    """Close the RabbitMQ connection."""
    global _connection, _publish_channel

    _publish_channel = None
    if _connection is not None:
        await _connection.close()
        _connection = None
        logger.info("RabbitMQ connection closed")
