import os

import pytest
from beanie import init_beanie
from mongomock_motor import AsyncMongoMockClient

from app.configs.settings import DeploymentEnv, Settings
from app.models.AgentSchedule import AgentSchedule
from app.models.Article import Article
from app.models.Item import Item
from app.models.Proposal import Proposal
from app.models.Topic import Topic


@pytest.fixture(autouse=True)
async def _init_mock_db():
    """Initialise Beanie against an in-memory mock Mongo for each test."""
    client = AsyncMongoMockClient()
    await init_beanie(
        database=client["test_db"],
        document_models=[Item, Article, Topic, Proposal, AgentSchedule],
    )


def pytest_configure(config):
    """Allow plugins and conftest files to perform initial configuration.

    This hook is called for every plugin and initial conftest file
    after command line options have been parsed.

    After that, the hook is called for other conftest files as they are imported.

    This method executes at the start before the collection phase when executing tests.

    Args:
        config (pytest.Config): pytest config object
    """
    # Set environment variables using in-place reloading for pydantic Settings
    test_settings = Settings()
    os.environ["DEPLOYMENT_ENV"] = DeploymentEnv.TESTING
    test_settings.__init__()
