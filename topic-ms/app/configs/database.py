import logging

from beanie import init_beanie
from bson.binary import UuidRepresentation
from bson.codec_options import CodecOptions
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection

from app.configs.constants import MONGO_DB_NAME, MONGO_URI
from app.configs.settings import get_settings
from app.models.AgentSchedule import AgentSchedule
from app.models.Article import Article
from app.models.Item import Item
from app.models.Proposal import Proposal
from app.models.Topic import Topic

logger = logging.getLogger(__name__)

settings = get_settings()

# All Beanie Document models must be registered here.
DOCUMENT_MODELS = [Item, Article, Topic, Proposal, AgentSchedule]

# The articles collection lives in a different DB (internArticleDB) written by
# another service. Match its UUID _id values as standard-representation BSON so
# update_one filters find the existing doc instead of silently matching nothing.
_UUID_CODEC = CodecOptions(uuid_representation=UuidRepresentation.STANDARD)

_client: AsyncIOMotorClient | None = None


async def init_db() -> None:
    """Connect to MongoDB and initialise Beanie ODM with all document models."""
    global _client

    logger.info(f"Connecting to MongoDB at {MONGO_URI} (db={MONGO_DB_NAME})")
    _client = AsyncIOMotorClient(MONGO_URI)
    await init_beanie(
        database=_client[MONGO_DB_NAME],
        document_models=DOCUMENT_MODELS,
    )
    logger.info("MongoDB connection initialised")


def get_article_collection() -> AsyncIOMotorCollection:
    """Return the canonical articles collection (internArticleDB.articles).

    Reuses the shared client but points at a different DB than Beanie, with the
    UUID codec set so update_one can match the existing article by its _id.
    """
    if _client is None:
        raise RuntimeError("init_db() must be called before get_article_collection()")
    db = _client.get_database(settings.ARTICLE_DB_NAME, codec_options=_UUID_CODEC)
    return db[settings.ARTICLE_COLLECTION_NAME]


async def close_db() -> None:
    """Close the MongoDB client connection."""
    global _client

    if _client is not None:
        _client.close()
        _client = None
        logger.info("MongoDB connection closed")
