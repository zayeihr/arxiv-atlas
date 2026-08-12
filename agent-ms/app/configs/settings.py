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

    COGNITO_USER_POOL_AUTHORITY: str = ""
    JWKS_KEYS_CACHE_EXPIRY: int = 3600  # in seconds

    COOKIE_KEY_ACCESS_TOKEN: str = "aen_access_token"
    COOKIE_KEY_REFRESH_TOKEN: str = "aen_refresh_token"

    FASTAPI_DOCS_URL: str = "/docs"
    FASTAPI_REDOC_URL: str = "/redoc"
    FASTAPI_ROOT_PATH: str = "/template"
    FASTAPI_SERVERS_LIST: list[str] = [""]

    # Topic MS (the only upstream this service talks to)
    TOPIC_MS_BASE_URL: str = "http://localhost:8000"

    # Agent-MS taxonomy tuning (Topic MS neither enforces nor exposes these)
    # SPLIT_ABSOLUTE_FLOOR is an env var so it can be retuned without a redeploy.
    SPLIT_ABSOLUTE_FLOOR: int = 80

    # Bedrock auth for the Claude reasoning nodes.
    AWS_REGION: str = "us-east-1"
    BEDROCK_MODEL_ID: str = "us.anthropic.claude-opus-4-8"
    # botocore reads this from os.environ, not from the pydantic Settings object.
    # We declare it here so it can live in .env, then bridge it into os.environ
    # in graph._get_llm() before the Bedrock client is built.
    AWS_BEARER_TOKEN_BEDROCK: str = ""

    model_config = SettingsConfigDict(
        env_file=".env", use_enum_values=True, extra="ignore"
    )


def _reconcile_pointers() -> None:
    """Stop an unfilled global from blanking a default, and say what's unfilled.

    A ``${...}`` whose global is undefined interpolates to an empty string, and
    an empty string from the dotenv file BEATS the field default above — so a
    half-filled root .env would silently replace e.g. BEDROCK_MODEL_ID with "",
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
