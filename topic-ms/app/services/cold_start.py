"""Cold-start topic discovery via KMeans clustering.

Bootstraps a topic taxonomy from an existing pile of articles: embed articles
-> cluster -> each cluster becomes a Topic -> backfill each article's topicId.
See COLD_START_GUIDE.md for the full plan.

Uses KMeans (not HDBSCAN): news articles form a continuum without the clean
density gaps HDBSCAN needs, so HDBSCAN dumped ~40% into noise and lumped the
rest into one blob. KMeans forces every article into one of k balanced clusters
— a better fit for this data, and it leaves nothing unclassified.

Stages: 1 (embed) -> 2 (cluster) -> 3 (label) -> 4 (persist).
`inspect_clusters()` is the dry run; `run_cold_start()` persists.
"""

import asyncio
import json
import logging

import numpy as np
from anthropic import APIStatusError, RateLimitError
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from app.configs.database import get_article_collection
from app.configs.settings import get_settings
from app.models.Topic import Topic
from app.services.embedding_store import embed_missing
from app.services.embeddings import embed_text
from app.services.fallback import _get_claude

logger = logging.getLogger(__name__)

settings = get_settings()

# How many sample articles from a cluster to show Claude when labeling.
_LABEL_SAMPLE_SIZE = 8

# Retries with exponential backoff when Claude labeling gets throttled.
_MAX_LABEL_RETRIES = 6

# Cohere v4 embeddings are 1536-dim; KMeans (like any distance method) behaves
# better after reducing to a handful of high-variance dimensions. ~20 gave the
# cleanest silhouette in testing.
_PCA_COMPONENTS = 20

# Adaptive k = _CLUSTER_FACTOR * sqrt(n_articles). Square-root scaling grows the
# taxonomy with the corpus but SUB-linearly, so it doesn't explode on huge
# inputs (500 -> ~47, 5k -> ~150, 50k -> ~474, 500k -> ~1500) while still giving
# a small corpus enough topics. Tuned so 5000 articles -> ~150 topics.
# We start slightly over-segmented on purpose: downstream agents will merge/split
# topics, and merging is easier than splitting. We deliberately DON'T use
# silhouette auto-k — on this continuum data it collapses to ~13 broad topics.
_CLUSTER_FACTOR = 2.121


async def fetch_article_vectors(
    limit: int | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Stage 1: load articles and embed their summaries into raw vectors.

    Returns (articles, vectors): `articles` is a list of dicts with _id, title
    and summarizedText (needed later to label clusters); `vectors` is an
    (n, 1536) float32 array aligned by index.

    limit caps how many articles to pull — use 50-100 while tuning so iteration
    stays fast; None means all of them. When limited, articles are sampled
    RANDOMLY (via $sample) so each run sees a different, unbiased slice rather
    than always the first N in insertion order.

    Vectors are persisted onto each article's `embedding` field as they're
    computed (see embed_missing), so a mid-run Bedrock outage loses at most
    the in-flight batch — a rerun only embeds articles still missing one.
    """
    collection = get_article_collection()
    match = {"summarizedText": {"$exists": True, "$ne": ""}}
    projection = {"_id": 1, "title": 1, "summarizedText": 1, "embedding": 1}

    if limit is not None:
        # $sample draws a random subset server-side, so runs aren't biased to
        # whatever happens to be inserted first.
        cursor = collection.aggregate(
            [{"$match": match}, {"$sample": {"size": limit}}, {"$project": projection}]
        )
    else:
        cursor = collection.find(match, projection=projection)

    articles: list[dict] = [doc async for doc in cursor]

    embedded = await embed_missing(collection, articles, "summarizedText")
    logger.info(f"Fetched {len(articles)} article vectors ({embedded} newly embedded)")
    return articles, np.array([a["embedding"] for a in articles], dtype=np.float32)


def cluster_vectors(vectors: np.ndarray, n_clusters: int | None = None) -> np.ndarray:
    """Stage 2: reduce dimensionality with PCA, then cluster with KMeans.

    Returns an integer label (0..k-1) per article. Unlike HDBSCAN, KMeans
    assigns EVERY article to a cluster — there is no noise label.

    n_clusters=None (default) scales k with the corpus size via
    _CLUSTER_FACTOR * sqrt(n) — sub-linear, so more articles -> more topics but
    not explosively. Pass an int to force a specific k instead.
    """
    n = vectors.shape[0]
    n_components = min(_PCA_COMPONENTS, n, vectors.shape[1])
    reduced = PCA(n_components=n_components, random_state=42).fit_transform(vectors)

    if n_clusters is not None:
        k = n_clusters
    else:
        # At least 2 topics; grow with sqrt(corpus size).
        k = max(2, round(_CLUSTER_FACTOR * (n**0.5)))
    k = min(k, n)  # can't have more clusters than articles

    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(reduced)
    logger.info(
        f"KMeans split {n} articles into {k} clusters (~{n // k} articles/topic)"
    )
    return labels


async def label_cluster(sample_articles: list[dict]) -> dict:
    """Stage 3: ask Claude for a {label, description} for one cluster.

    Few-shot prompted with the real topics already in topicDB so the output
    matches their house style (Title Case label, one-sentence "Coverage of..."
    description). Returns {"label": str, "description": str}.
    """
    # Show Claude the existing topics as the target style.
    existing = await Topic.find_all().to_list()
    examples = "\n".join(f"- {t.label}: {t.description}" for t in existing[:6])

    sample_text = "\n".join(
        f"- {a.get('title', '')}: {a.get('summarizedText', '')[:200]}"
        for a in sample_articles[:_LABEL_SAMPLE_SIZE]
    )

    prompt = (
        "You are naming a news topic. Below are sample articles that were "
        "grouped together by clustering. Write a single topic that describes "
        "what they have in common.\n\n"
        f"Match the style of these existing topics exactly:\n{examples}\n\n"
        f"Sample articles in this cluster:\n{sample_text}\n\n"
        'Return ONLY a JSON object with two keys: "label" (Title Case, 2-5 '
        'words) and "description" (one sentence, ~75-130 chars, starting with '
        '"Coverage of"). No other text.'
    )

    # Retry with backoff on throttling so a 300+ topic run doesn't die partway.
    for attempt in range(_MAX_LABEL_RETRIES):
        try:
            response = await _get_claude().messages.create(
                model=settings.CLAUDE_MODEL_ID,
                max_tokens=200,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except (RateLimitError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            # Only back off on throttling/overload; re-raise real errors.
            if not isinstance(e, RateLimitError) and status not in (429, 503):
                raise
            wait = 2 ** (attempt + 1)
            logger.warning(
                f"Claude throttled, backing off {wait}s (attempt {attempt + 1})"
            )
            await asyncio.sleep(wait)
    else:
        raise RuntimeError(
            f"Claude still throttling after {_MAX_LABEL_RETRIES} retries"
        )

    raw = response.content[0].text.strip()
    # Claude sometimes wraps JSON in ```; strip to the outer braces.
    raw = raw[raw.find("{") : raw.rfind("}") + 1]
    return json.loads(raw)


async def _build_clusters(limit: int | None, n_clusters: int | None) -> list[dict]:
    """Shared core: embed -> cluster -> label.

    Returns one dict per cluster with the Claude label, description, and the
    full member article docs. Used by both the dry-run inspector and the
    persisting cold-start run.
    """
    articles, vectors = await fetch_article_vectors(limit=limit)
    labels = cluster_vectors(vectors, n_clusters=n_clusters)

    cluster_ids = sorted(set(labels))
    total = len(cluster_ids)
    clusters: list[dict] = []
    for n, cluster_id in enumerate(cluster_ids, start=1):
        members = [articles[i] for i in range(len(articles)) if labels[i] == cluster_id]
        topic = await label_cluster(members)
        clusters.append(
            {
                "cluster_id": int(cluster_id),
                "label": topic.get("label"),
                "description": topic.get("description"),
                "members": members,
            }
        )
        pct = 100 * n // total
        logger.info(
            f"[label] {n}/{total} ({pct}%) — cluster {cluster_id} "
            f"({len(members)} articles) -> {topic.get('label')}"
        )
    return clusters


async def inspect_clusters(
    limit: int = 500, n_clusters: int | None = None
) -> list[dict]:
    """Dry run: embed -> cluster -> label, then RETURN proposed topics.

    Writes NOTHING to the database. Use this to eyeball whether the clusters
    make sense and the labels look right before running the real cold start.
    n_clusters=None auto-picks k via the silhouette sweep.
    """
    clusters = await _build_clusters(limit, n_clusters)
    return [
        {
            "cluster_id": c["cluster_id"],
            "size": len(c["members"]),
            "label": c["label"],
            "description": c["description"],
            "sample_titles": [m.get("title") for m in c["members"][:3]],
        }
        for c in clusters
    ]


async def run_cold_start(
    limit: int | None = None,
    n_clusters: int | None = None,
    wipe: bool = True,
) -> list[dict]:
    """Stage 4: embed -> cluster -> label, then PERSIST to the databases.

    For each cluster: create a Topic (label + description) in internTopicDB
    — which triggers Atlas to embed it, just like manual topic creation — then
    stamp that topic's id onto every member article's topicId in internArticleDB.

    - wipe=True (default): DELETES all existing topics first, for a clean
      regenerate-the-whole-taxonomy run. Destructive; any article still pointing
      at an old topic gets a stale topicId until this run reclassifies it.
    - wipe=False: appends to existing topics instead.
    - Overwrites topicId on member articles unconditionally.
    - limit=None (default) clusters EVERY article; pass a number for a random
      sample (e.g. a smaller trial write).

    Returns a summary per created topic. This WRITES to the DB.
    """
    clusters = await _build_clusters(limit, n_clusters)
    article_collection = get_article_collection()

    if wipe:
        deleted = await Topic.get_motor_collection().delete_many({})
        logger.warning(
            f"WIPED {deleted.deleted_count} existing topics from internTopicDB"
        )

    summary: list[dict] = []
    for c in clusters:
        # Create the topic; Beanie generates its UUID id and Atlas auto-embeds it.
        topic = Topic(
            label=c["label"],
            description=c["description"],
            embedding=await embed_text(c["description"]),
        )
        await topic.insert()

        member_ids = [m["_id"] for m in c["members"]]
        result = await article_collection.update_many(
            {"_id": {"$in": member_ids}},
            {"$set": {"topicId": topic.id}},
        )
        logger.info(
            f"Created topic '{topic.label}' (id={topic.id}), "
            f"tagged {result.modified_count}/{len(member_ids)} articles"
        )
        summary.append(
            {
                "topic_id": str(topic.id),
                "label": topic.label,
                "articles_tagged": result.modified_count,
            }
        )
    return summary


# --- Background runner for the "one button" API ---------------------------
# Module-level status the API polls. Simple in-process state: fine for a single
# worker; a server restart resets it to idle (the job itself is idempotent —
# rerunning just rebuilds the taxonomy from scratch).
_STATUS: dict = {"state": "idle", "topics_created": 0, "error": None}

# How many times to auto-rerun the whole job if it dies (e.g. Bedrock outage
# past the per-call retries). Each rerun resumes embedding from the disk cache.
_MAX_JOB_RETRIES = 5


def get_status() -> dict:
    """Current cold-start job status for the API to report to the frontend."""
    return dict(_STATUS)


def is_running() -> bool:
    return _STATUS["state"] == "running"


async def run_cold_start_job(
    limit: int | None = None, n_clusters: int | None = None
) -> None:
    """Fire-and-forget wrapper: run the cold start, auto-retrying on failure.

    Updates _STATUS so the frontend can poll. Retries the WHOLE job on any
    exception; because embeddings are checkpointed to disk, each retry resumes
    rather than re-embedding everything, so it eventually pushes through
    transient Bedrock outages.
    """
    _STATUS.update(state="running", topics_created=0, error=None)
    for attempt in range(1, _MAX_JOB_RETRIES + 1):
        try:
            summary = await run_cold_start(limit=limit, n_clusters=n_clusters)
            _STATUS.update(state="done", topics_created=len(summary), error=None)
            logger.info(f"Cold start job done: {len(summary)} topics")
            return
        except Exception as e:
            wait = 60 * attempt
            logger.warning(
                f"Cold start job failed (attempt {attempt}/{_MAX_JOB_RETRIES}): "
                f"{e!r} — retrying in {wait}s"
            )
            _STATUS["error"] = f"attempt {attempt} failed: {e}"
            await asyncio.sleep(wait)

    _STATUS.update(state="failed")
    logger.error(f"Cold start job gave up after {_MAX_JOB_RETRIES} attempts")


async def _main() -> None:
    """Run cold start from the command line.

    Usage:
        python -m app.services.cold_start [limit] [n_clusters] [--write]

    Without --write it's a DRY RUN (prints proposed topics, writes nothing).
    With --write it PERSISTS: WIPES existing topics, creates the new ones, and
    stamps topicId on articles.

    limit defaults to "all articles" for --write and 500 for the dry run; pass
    a number (or "all") to override.

    e.g.  python -m app.services.cold_start                 # dry run, 500 sample
          python -m app.services.cold_start 500 12          # dry run, explicit
          python -m app.services.cold_start all 12 --write  # real run, all articles
    """
    import sys

    from app.configs.database import close_db, init_db

    # Article titles are multilingual (CJK, Indonesian, etc.); the default
    # Windows console codec (cp1252) can't encode them and crashes on print.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = [a for a in sys.argv[1:] if a != "--write"]
    write = "--write" in sys.argv

    # "all" (or omitted in write mode) => None => cluster every article.
    if args and args[0] != "all":
        limit: int | None = int(args[0])
    else:
        limit = None if write else 500
    # k omitted or "auto" => None => silhouette sweep picks it.
    n_clusters: int | None = (
        int(args[1]) if len(args) > 1 and args[1] != "auto" else None
    )
    k_label = n_clusters if n_clusters is not None else "auto"

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    await init_db()
    try:
        if write:
            print(
                f"*** WRITING to DB — WIPES existing topics "
                f"(limit={limit or 'ALL'}, n_clusters={k_label}) ***"
            )
            summary = await run_cold_start(limit=limit, n_clusters=n_clusters)
            print(f"\n=== CREATED {len(summary)} TOPICS ===")
            for s in summary:
                print(f"  {s['label']} — {s['articles_tagged']} articles tagged")
        else:
            proposals = await inspect_clusters(limit=limit, n_clusters=n_clusters)
            print(
                f"\n=== PROPOSED TOPICS " f"(limit={limit}, n_clusters={k_label}) ==="
            )
            print(f"nothing written to DB | clusters found: {len(proposals)}\n")
            for p in proposals:
                print(f"[{p['size']:3}] {p['label']} — {p['description']}")
                print(f"      e.g. {p['sample_titles']}")
    finally:
        await close_db()


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
