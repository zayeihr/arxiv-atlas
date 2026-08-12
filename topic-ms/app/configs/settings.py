import os
import re
import warnings
from enum import StrEnum
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

_SERVICE_ENV = Path(__file__).resolve().parents[2] / ".env"
_ROOT_ENV = Path(
    os.environ.get("ATLAS_ROOT_ENV_FILE") or _SERVICE_ENV.parents[1] / ".env"
)


def _load_root_env() -> None:
    """Put the monorepo-root .env into the environment.

    The root .env is the single source of truth for real values; this service's
    own .env holds only pointers (``FIELD=${ATLAS_FIELD}``). python-dotenv
    resolves ``${...}`` against ``os.environ``, so the root file has to be
    loaded BEFORE pydantic reads the service .env.

    ``override=False`` means a real environment variable always wins, which is
    what keeps k8s ConfigMap/Secret and ``docker compose`` injection
    authoritative over any file on disk. A missing root file is not an error —
    in a container there is none (.env is in .dockerignore) because the resolved
    values are injected directly.
    """
    if _ROOT_ENV.is_file():
        load_dotenv(_ROOT_ENV, override=False)


_load_root_env()


class DeploymentEnv(StrEnum):
    DEVT = "DEVT"
    STAGING = "STAGING"
    PROD = "PROD"
    TESTING = "TESTING"


class Settings(BaseSettings):
    # [Mandatory env var]
    DEPLOYMENT_ENV: DeploymentEnv
    SERVICE_NAME: str

    # [Optional env var]
    SERVICE_VERSION: str = "1.0.0"
    # Placeholder deployed origin in this public copy — override per environment.
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "https://app.example.com"]

    # MongoDB
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGO_DB_NAME: str = "topic_ms"
    # Separate DB/collection that owns the canonical articles; the classifier
    # writes the matched topicId back onto the article doc that lives there.
    ARTICLE_DB_NAME: str = "internArticleDB"
    ARTICLE_COLLECTION_NAME: str = "articles"

    # RabbitMQ
    RABBITMQ_HOST: str = "localhost"
    RABBITMQ_PORT: int = 5672
    RABBITMQ_USER: str = "guest"
    RABBITMQ_PASS: str = "guest"
    # CloudAMQP shared instances name the vhost after the user; empty = default
    RABBITMQ_VHOST: str = ""
    RABBITMQ_MANAGEMENT_URL: str = ""
    RABBITMQ_ARTICLE_QUEUE: str = "q.articles-for-topic"

    COGNITO_USER_POOL_AUTHORITY: str = ""
    JWKS_KEYS_CACHE_EXPIRY: int = 3600  # in seconds

    COOKIE_KEY_ACCESS_TOKEN: str = "aen_access_token"
    COOKIE_KEY_REFRESH_TOKEN: str = "aen_refresh_token"

    FASTAPI_DOCS_URL: str = "/docs"
    FASTAPI_REDOC_URL: str = "/redoc"
    FASTAPI_ROOT_PATH: str = "/template"
    FASTAPI_SERVERS_LIST: list[str] = [""]

    # AWS
    AWS_REGION: str = ""
    AWS_BEARER_TOKEN_BEDROCK: str = ""
    CLAUDE_CODE_USE_BEDROCK: str = ""
    AWS_PROFILE: str = ""
    CLAUDE_MODEL_ID: str = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    CONFIDENCE_THRESHOLD: float = 0.65
    TOPIC_SIMILARITY_THRESHOLD: float = 0.85
    # Above this many embedded articles, a single random `sample` draw is too
    # noisy to trust near the 0.55 split gate — take COHERENCE_SAMPLE_ROUNDS
    # independent draws instead and average them.
    COHERENCE_MULTI_SAMPLE_THRESHOLD: int = 200
    COHERENCE_SAMPLE_ROUNDS: int = 3

    model_config = SettingsConfigDict(
        env_file=".env", use_enum_values=True, extra="ignore"
    )

    @property
    def MONGO_URI(self) -> str:
        """Alias kept so the rest of the app can keep importing MONGO_URI."""
        return self.MONGODB_URI

    @property
    def RABBITMQ_URL(self) -> str:
        """Assemble the AMQP URL from the parts in .env.

        Port 5671 is the TLS port (CloudAMQP), so use the secure ``amqps`` scheme;
        the plain 5672 uses ``amqp``.
        """
        scheme = "amqps" if self.RABBITMQ_PORT == 5671 else "amqp"
        return (
            f"{scheme}://{self.RABBITMQ_USER}:{self.RABBITMQ_PASS}"
            f"@{self.RABBITMQ_HOST}:{self.RABBITMQ_PORT}/{self.RABBITMQ_VHOST}"
        )


def _reconcile_pointers() -> None:
    """Stop an unfilled global from blanking a default, and say what's unfilled.

    A ``${...}`` whose global is undefined interpolates to an empty string, and
    an empty string from the dotenv file BEATS the field default above — so a
    half-filled root .env would silently replace e.g. CLAUDE_MODEL_ID with "",
    and the failure surfaces much later as a confusing Bedrock error.

    Rather than refuse to start, seed each unfilled global with the field's own
    default so the default survives, and warn with the list still to fill in.
    Mandatory fields have no default to fall back on, so those still fail — but
    they fail as an ordinary pydantic validation error, which names the field.

    A global that is defined-but-empty is deliberate (AWS_PROFILE) and is left
    exactly as it is.
    """
    if not _SERVICE_ENV.is_file():
        # Container: no pointer file, values injected already. Nothing to do.
        return

    pointers = re.findall(
        r"^\s*([A-Za-z_]\w*)\s*=\s*\$\{([A-Za-z_]\w*)\}\s*$",
        _SERVICE_ENV.read_text(encoding="utf-8-sig"),
        re.MULTILINE,
    )
    unfilled = []
    for field, global_name in pointers:
        if global_name in os.environ:
            continue
        unfilled.append(global_name)
        info = Settings.model_fields.get(field)
        if info is not None and not info.is_required():
            os.environ[global_name] = str(info.default)

    if unfilled:
        warnings.warn(
            f"{_SERVICE_ENV.name}: {len(unfilled)} global(s) not set in "
            f"{_ROOT_ENV} — falling back to the defaults in settings.py. "
            f"Fill these in (see .env.template at the monorepo root): "
            f"{', '.join(sorted(unfilled))}",
            RuntimeWarning,
            stacklevel=2,
        )


_reconcile_pointers()


# @lru_cache
def get_settings() -> Settings:
    return Settings()
