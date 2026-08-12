import json
import logging
from datetime import datetime
from uuid import UUID

from app.configs.database import get_article_collection
from app.services.classifier import classify_article

logger = logging.getLogger(__name__)

# Running tallies for the current push batch. NOTE: these are module-level
# globals, so they only work correctly with a SINGLE consumer process — run just
# one `pdm run start`. Two terminals = two consumers splitting the messages, and
# each keeps its own separate count (that's what broke the tally last time).
# "changed" = topicId written; "untouched" = classified but no DB change;
# "failed" = errored/dead-lettered. begin_batch() sets how many to expect.
_changed = 0
_untouched = 0
_failed = 0
_expected: int | None = None


def begin_batch(expected: int) -> None:
    """Called by the push endpoint before publishing: reset tallies and record
    how many articles to expect, so we can announce when the batch completes."""
    global _changed, _untouched, _failed, _expected
    _changed = _untouched = _failed = 0
    _expected = expected
    logger.info(f"[batch] expecting {expected} articles to be classified")


def get_batch_status() -> dict:
    """Live tallies for the current push batch, for the status endpoint.

    NOTE: in-memory + single-process only (same caveat as the counters). A
    server restart resets these, so after a mid-run restart the numbers reflect
    only what's been processed since — not the whole original batch.
    """
    processed = _changed + _untouched + _failed
    remaining = None if _expected is None else max(0, _expected - processed)
    done = _expected is not None and processed >= _expected
    return {
        "expected": _expected,
        "changed": _changed,
        "untouched": _untouched,
        "failed": _failed,
        "processed": processed,
        "remaining": remaining,
        "done": done,
    }


def record_failure() -> None:
    """Called by the consumer wrapper when a message errors out (dead-lettered)."""
    global _failed
    _failed += 1
    _maybe_log_completion()


def _maybe_log_completion() -> None:
    """If every expected article has been accounted for, log the final summary."""
    if _expected is None:
        return
    if _changed + _untouched + _failed < _expected:
        return
    if _failed == 0:
        logger.info(
            f"[batch] DONE — all {_expected} articles classified "
            f"({_changed} changed, {_untouched} left untouched)"
        )
    else:
        logger.warning(
            f"[batch] DONE with failures — {_changed} changed, "
            f"{_untouched} untouched, {_failed} FAILED to classify "
            f"out of {_expected}"
        )


async def handle_article_message(body: bytes) -> None:
    """Process a single article message from RabbitMQ.

    The article already lives in internArticleDB (written by the Article MS);
    this message just asks us to classify it. We classify the summary and write
    the matched topicId back onto the existing article doc by its _id.

    Raises on malformed/invalid payloads so the caller can requeue or dead-letter.
    """
    global _changed, _untouched

    payload = json.loads(body)

    article_id = UUID(payload["id"])
    title = payload["title"]

    result_cls = await classify_article(payload["summarizedText"])
    if not result_cls:
        _untouched += 1
        logger.info(
            f"No confident topic for '{title}' (id={article_id}), skipping "
            f"[changed={_changed}, untouched={_untouched}]"
        )
        _maybe_log_completion()
        return

    # Update-only (not upsert): if the article isn't in internArticleDB we do
    # nothing and warn, rather than create a half-populated duplicate. Stamp the
    # matched topicId AND classification provenance in the same write.
    collection = get_article_collection()
    result = await collection.update_one(
        {"_id": article_id},
        {
            "$set": {
                "topicId": UUID(result_cls.topic_id),
                "classifiedBy": result_cls.method,
                "confidence": result_cls.confidence,
                "classifiedAt": datetime.now(),
            }
        },
    )

    if result.matched_count == 0:
        _untouched += 1
        logger.warning(
            f"Article '{title}' (id={article_id}) not found in internArticleDB, "
            f"topicId not written [changed={_changed}, untouched={_untouched}]"
        )
    elif result.modified_count == 0:
        _untouched += 1
        logger.info(
            f"Article '{title}' (id={article_id}) already had topicId "
            f"{result_cls.topic_id}, no change written "
            f"[changed={_changed}, untouched={_untouched}]"
        )
    else:
        _changed += 1
        logger.info(
            f"topicId update OK: '{title}' (id={article_id}) → topic "
            f"{result_cls.topic_id} [changed={_changed}, untouched={_untouched}]"
        )
    _maybe_log_completion()
