"""Cohere embed-v4 text embeddings via Bedrock.

Pure client: text in, vectors out. Used to embed both topics and articles
(see embedding_store.py for what text field and Mongo doc each maps to).
This is separate from the Atlas autoEmbed index (Voyage), which powers live
vector search but never hands the raw vector back — anything that needs the
actual numbers (clustering, similarity, future merge/split agents) goes
through here instead.
"""

import asyncio
import json
import logging
import os
import time

import boto3
from botocore.exceptions import ClientError

from app.configs.settings import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

# Cohere embed-v4 → 1536-dim vectors. Must use the region-prefixed inference
# profile id; the bare "cohere.embed-v4:0" rejects on-demand invocation.
_COHERE_MODEL_ID = "us.cohere.embed-v4:0"

# Cohere lets you hint the downstream task; "clustering" is exactly our use.
_INPUT_TYPE = "clustering"

# Cohere accepts a batch of texts per call; keep batches modest to stay under
# the model's per-request token/size limits. Public so callers (e.g.
# embedding_store.py) can persist results after each batch rather than only
# after the whole set finishes.
BATCH_SIZE = 96

# Bedrock throttles on tokens-per-minute AND throws transient server errors.
# Pause briefly between batches, and on any transient error back off
# (2s, 4s, 8s, ...) and retry rather than crash a long full-corpus run.
_BATCH_PAUSE_SECONDS = 1.0
_MAX_THROTTLE_RETRIES = 8

# Bedrock error codes that just mean "try again" — all get retried with backoff.
_TRANSIENT_ERRORS = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "ModelNotReadyException",
}

_client = None


def _get_bedrock():
    """Lazy-init a bedrock-runtime client authed by the Bedrock bearer token.

    Two gotchas handled here:
    - pydantic-settings loads .env into the settings object, NOT os.environ,
      but botocore reads AWS_BEARER_TOKEN_BEDROCK from the env — so export it.
    - AWS_PROFILE in .env is an account id, not a real local profile; left set
      it makes boto3 raise ProfileNotFound, so we clear it for this client.
    """
    global _client
    if _client is None:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = settings.AWS_BEARER_TOKEN_BEDROCK
        os.environ.pop("AWS_PROFILE", None)
        _client = boto3.Session(profile_name=None).client(
            "bedrock-runtime", region_name=settings.AWS_REGION
        )
    return _client


def _invoke(texts: list[str]) -> list[list[float]]:
    """Embed one batch of texts, returning a vector (1536 floats) per text.

    Retries with exponential backoff on Bedrock throttling so a big run doesn't
    die partway through; re-raises any other error and gives up after
    _MAX_THROTTLE_RETRIES throttles.
    """
    for attempt in range(_MAX_THROTTLE_RETRIES):
        try:
            resp = _get_bedrock().invoke_model(
                modelId=_COHERE_MODEL_ID,
                body=json.dumps({"texts": texts, "input_type": _INPUT_TYPE}),
            )
            # v4 nests vectors under embeddings.float (not Titan's flat "embedding").
            return json.loads(resp["body"].read())["embeddings"]["float"]
        except ClientError as e:
            # Back off on ANY transient Bedrock error (throttling, service
            # unavailable, internal server — they all mean "try again"). Only
            # non-transient errors (auth, validation) get re-raised immediately.
            code = e.response["Error"]["Code"]
            if code not in _TRANSIENT_ERRORS:
                raise
            wait = 2 ** (attempt + 1)
            logger.warning(
                f"Bedrock {code}, backing off {wait}s (attempt {attempt + 1})"
            )
            time.sleep(wait)
    raise RuntimeError(f"Bedrock still failing after {_MAX_THROTTLE_RETRIES} retries")


async def embed_text(text: str) -> list[float]:
    """Return the embedding (1536 floats) for a single piece of text.

    Runs the blocking Bedrock call in a thread so it doesn't stall the event
    loop — matters here because this is called from request-handling code
    (e.g. topic import), not just standalone scripts.
    """
    result = await asyncio.to_thread(_invoke, [text])
    return result[0]


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts, batching under the hood. Order matches the input.

    Each batch's blocking Bedrock call runs in a thread (asyncio.to_thread) so
    a long full-corpus embed doesn't freeze the server's event loop — without
    this, nothing else (status polling, other requests) could be served while
    embedding was in progress. Pauses briefly between batches to stay under
    Bedrock's tokens-per-minute limit; _invoke handles any throttle that still
    slips through.
    """
    vectors: list[list[float]] = []
    n_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    for i, start in enumerate(range(0, len(texts), BATCH_SIZE)):
        batch = await asyncio.to_thread(_invoke, texts[start : start + BATCH_SIZE])
        vectors.extend(batch)
        pct = 100 * (i + 1) // n_batches
        logger.info(
            f"[embed] batch {i + 1}/{n_batches} ({pct}%) — {len(vectors)} vectors"
        )
        if i + 1 < n_batches:
            await asyncio.sleep(_BATCH_PAUSE_SECONDS)
    return vectors
