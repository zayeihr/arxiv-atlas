import asyncio
import logging
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.configs.settings import get_settings
from app.consumers.article_consumer import get_batch_status
from app.models.Api import ApiResponse
from app.services.article_push import push_articles_to_rabbitmq
from app.services.cold_start import get_status, is_running, run_cold_start_job
from app.services.embedding_store import embed_and_store
from app.services.taxonomy_service import (
    get_all_topics,
    get_similar_topics,
    get_topic_articles,
    get_topic_coherence,
    get_topic_distribution,
    get_topic_sample,
)
from app.services.topic_import import import_topics_from_excel
from app.utils.auth_util import get_protected_dependency

logger = logging.getLogger(__name__)

router = APIRouter()

settings = get_settings()

# Requires a valid token in STAGING/PROD; no-op in DEVT/TESTING so local runs
# aren't blocked. Cold start is destructive (wipes + rebuilds the taxonomy), so
# it must not be open to anyone in a deployed environment.
PROTECTED = get_protected_dependency()


@router.post("/topics/cold-start", dependencies=[PROTECTED])
async def start_cold_start_endpoint() -> ApiResponse[dict]:
    """Kick off a full cold-start run in the background and return immediately.

    The job takes many minutes (embed thousands of articles -> cluster -> label
    with Claude -> wipe + rebuild topics), far longer than an HTTP request can
    stay open — so we launch it as a background task and return right away. The
    task auto-retries on transient failures, resuming from the embedding cache.
    Poll GET /topics/cold-start for progress.
    """
    if is_running():
        return ApiResponse(data={"status": "already_running", **get_status()})

    # Fire-and-forget: runs after this response is sent.
    asyncio.create_task(run_cold_start_job())
    return ApiResponse(data={"status": "started", **get_status()})


@router.get("/topics/cold-start")
async def cold_start_status_endpoint() -> ApiResponse[dict]:
    """Report cold-start job status (idle / running / done / failed)."""
    return ApiResponse(data=get_status())


@router.post("/topics/import", dependencies=[PROTECTED])
async def import_topics_endpoint(file: UploadFile = File(...)) -> ApiResponse[dict]:  # noqa: B008
    """Upload an .xlsx of topics (columns: label, description) and insert them.

    Appends to the existing taxonomy (does NOT wipe). Inserting each topic
    triggers Atlas to auto-embed it, same as manual creation. Returns how many
    were imported. Fast enough to run inline — no background task needed.
    """
    if not (file.filename or "").lower().endswith(".xlsx"):
        raise HTTPException(status_code=400, detail="Please upload an .xlsx file")

    contents = await file.read()
    try:
        result = await import_topics_from_excel(contents)
    except ValueError as e:
        # Bad file / missing columns / no rows -> clean 400, not a 500.
        raise HTTPException(status_code=400, detail=str(e)) from e

    return ApiResponse(data=result)


@router.post("/topics/push-articles", dependencies=[PROTECTED])
async def push_articles_endpoint(limit: int | None = None) -> ApiResponse[dict]:
    """Push articles from internArticleDB onto q.articles-for-topic.

    Test harness: feeds real articles through the same queue the Article MS uses,
    so the full consume -> classify -> stamp-topicId pipeline runs end-to-end.
    The consumer processes them asynchronously; this returns once all are
    published. Pass ?limit=N to send only the first N (default: all).
    """
    result = await push_articles_to_rabbitmq(limit=limit)
    return ApiResponse(data=result)


@router.get("/topics/push-articles")
async def push_articles_status_endpoint() -> ApiResponse[dict]:
    """Report live progress of the current push batch (changed / untouched /
    failed / remaining). Poll this while the consumer classifies.

    Counters are in-memory and single-process: a server restart resets them, so
    after a mid-run restart the numbers only reflect work done since the restart.
    """
    return ApiResponse(data=get_batch_status())


@router.post("/topics/embeddings", dependencies=[PROTECTED])
async def embed_endpoint(
    target: Literal["topic", "article"], limit: int | None = None
) -> ApiResponse[dict]:
    """Backfill the `embedding` field on topic or article docs that lack one.

    Idempotent: only embeds docs missing `embedding`, so it's safe to call
    repeatedly (e.g. after new topics/articles are added). Pass ?limit=N to
    cap how many are embedded this call (default: all missing).
    """
    result = await embed_and_store(target, limit=limit)
    return ApiResponse(data=result)


@router.get("/topics")
async def list_topics_endpoint() -> ApiResponse[list[dict]]:
    """Full taxonomy list with each topic's live article count.

    Backs the operator "browse topics" view. Unlike /topics/distribution
    (which returns only {topic_id: count} and an "unclassified" bucket) and
    /topics/similar (only pairs above a threshold), this returns every topic
    with its label and description. articleCount is the same number
    /distribution reports for that topic. Sorted by label; empty list (not a
    404) when there are no topics. Read-only, no PROTECTED — same trust level
    as the other topic GETs.
    """
    return ApiResponse(data=await get_all_topics())


@router.get("/topics/distribution")
async def topic_distribution_endpoint() -> ApiResponse[dict]:
    """Article count per topicId, for the orchestrator agent's get_distribution tool.

    Feeds the split-candidate gate (90th percentile + absolute floor): the
    orchestrator needs to see which topics have accumulated an anomalously
    large share of articles before it's worth running propose_split on them.
    Read-only aggregation — no PROTECTED, Agent MS is a trusted caller.
    """
    return ApiResponse(data=await get_topic_distribution())


@router.get("/topics/similar")
async def similar_topics_endpoint(
    threshold: float = settings.TOPIC_SIMILARITY_THRESHOLD,
) -> ApiResponse[list[dict]]:
    """Topic pairs whose description embeddings are more similar than `threshold`.

    Backs the orchestrator's get_similar tool, which uses this to find
    merge candidates — two topics covering near-identical ground are worth
    a propose_merge look. Pass ?threshold=0.0-1.0 to override the default
    (TOPIC_SIMILARITY_THRESHOLD in .env) for a single call.
    """
    return ApiResponse(data=await get_similar_topics(threshold))


@router.get("/topics/{topic_id}/sample")
async def topic_sample_endpoint(topic_id: UUID, n: int = 10) -> ApiResponse[list[dict]]:
    """Random sample of up to `n` articles belonging to `topic_id`.

    Both propose_merge and propose_split need to read real article content
    (not just the topic's label/description) before deciding whether a
    merge/split makes sense — this is how those sub-agents see actual
    coverage. summarizedText is truncated for prompt budget, not display.
    """
    return ApiResponse(data=await get_topic_sample(topic_id, n))


@router.get("/topics/{topic_id}/articles")
async def topic_articles_endpoint(
    topic_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> ApiResponse[dict]:
    """Paginated full article set for one topic, for the browse-topics detail view.

    Distinct from /sample (a random truncated sample sized for LLM prompt
    budget): this is for display, so summarizedText is returned in full and the
    response carries `total` (the topic's full article count) for the pager UI.
    Each item has both `title` (original-language headline, often CJK) and
    `translatedTitle` (English) — an English operator UI wants the latter.
    Newest-classified articles come first. An unknown topic_id returns empty
    items with total 0 (no 404, consistent with /sample). Read-only, no
    PROTECTED — same trust level as the other topic GETs.
    """
    return ApiResponse(data=await get_topic_articles(topic_id, limit, offset))


@router.get("/topics/{topic_id}/coherence")
async def topic_coherence_endpoint(
    topic_id: UUID, sample: int = 50
) -> ApiResponse[dict]:
    """Average pairwise cosine similarity among a sample of `topic_id`'s articles.

    propose_split's Gate 2: a topic must be both large (Gate 1, already
    checked by the agent via /topics/distribution) AND incoherent (this score
    < 0.55) before sub-clustering it into smaller topics is worth running — a
    big topic that's still tightly coherent doesn't need splitting.
    """
    coherence = await get_topic_coherence(topic_id, sample)
    return ApiResponse(data={"topic_id": str(topic_id), "coherence": coherence})
