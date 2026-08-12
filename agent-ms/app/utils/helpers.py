# contain reusable function
from datetime import datetime, timezone

from app.configs.constants import DEPLOYMENT_ENV
from app.configs.settings import DeploymentEnv


def parse_utc(iso_string: str) -> datetime:
    """Parse an ISO datetime string, treating a naive result as UTC.

    MongoDB's BSON datetime type has no timezone concept — even though we write
    timezone-aware timestamps, a round trip through Topic MS's Mongo storage
    silently strips the offset, so what comes back may be naive even though it's
    always actually UTC. Attach UTC explicitly rather than trust the string to
    carry its own offset. (Same species of BSON-representation mismatch as the
    UUID cases documented in JOURNEY.md.)
    """
    parsed = datetime.fromisoformat(iso_string)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def override_decorator_on_test_env_wrapper(decorator, **kwargs):
    """Wrap decorator with this method to override the decorator to perform nothing when
    running pytest. This prevents external methods/dependencies from executing.

    Upon running pytest, DEPLOYMENT_ENV will be set to TESTING at conftest.py file.

    Args:
        decorator: decorator method
    """

    def no_op_decorator(func):
        return func

    return (
        no_op_decorator
        if DEPLOYMENT_ENV == DeploymentEnv.TESTING
        else decorator(**kwargs)
    )
