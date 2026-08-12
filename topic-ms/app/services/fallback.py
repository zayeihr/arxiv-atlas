import logging

from anthropic import AsyncAnthropicBedrock

from app.configs.settings import get_settings
from app.models.Topic import Topic

logger = logging.getLogger(__name__)

settings = get_settings()

_claude = None


def _get_claude() -> AsyncAnthropicBedrock:
    """Lazy-init so the app imports fine before Bedrock credentials exist."""
    global _claude
    if _claude is None:
        # AWS_BEARER_TOKEN_BEDROCK is a Bedrock API key (bearer token), not an
        # access/secret pair. Pass it explicitly as api_key — pydantic-settings
        # loads .env into the settings object, NOT into os.environ, so the SDK's
        # env auto-detection finds nothing under uvicorn ("could not resolve
        # credentials from session").
        _claude = AsyncAnthropicBedrock(
            aws_region=settings.AWS_REGION,
            api_key=settings.AWS_BEARER_TOKEN_BEDROCK,
        )
    return _claude


async def classify_with_claude(summarized_text: str) -> str | None:
    """Ask Claude to pick the best topic when vector search wasn't confident.

    Fetches every topic in internTopicDB and hands Claude the full list plus
    the article summary, so it reasons over real candidates rather than
    guessing blind. Returns the matched topic id (as a str) or None if no
    topic fits / Claude's answer doesn't match a real topic id.
    """
    topics = await Topic.find_all().to_list()
    if not topics:
        logger.warning("No topics in DB, Claude fallback cannot classify")
        return None

    topic_list = "\n".join(f"- {t.id}: {t.label} — {t.description}" for t in topics)

    response = await _get_claude().messages.create(
        model=settings.CLAUDE_MODEL_ID,
        max_tokens=100,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are classifying a news article into exactly one topic.\n\n"
                    f"Article summary:\n{summarized_text}\n\n"
                    f"Available topics:\n{topic_list}\n\n"
                    "Read the summary and every topic carefully, then pick the "
                    "single best-fitting topic. Return only its id, nothing "
                    "else. If genuinely none of the topics fit, return exactly: NONE"
                ),
            }
        ],
    )
    answer = response.content[0].text.strip()

    if answer == "NONE":
        logger.info("Claude found no fitting topic, leaving unclassified")
        return None

    # Guard against hallucinated ids — only accept ids that actually exist.
    valid_ids = {str(t.id) for t in topics}
    if answer not in valid_ids:
        logger.warning(f"Claude returned unknown topic id: {answer!r}")
        return None

    matched_label = next(t.label for t in topics if str(t.id) == answer)
    logger.info(f"Claude matched topic '{matched_label}' (id={answer})")
    return answer
