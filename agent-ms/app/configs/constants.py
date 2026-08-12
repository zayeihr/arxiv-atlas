# contain constant variable, should be in all CAPS e.g. ACCESS_TOKEN

from zoneinfo import ZoneInfo

from app.configs.settings import get_settings

DEPLOYMENT_ENV = get_settings().DEPLOYMENT_ENV
SERVICE_NAME = get_settings().SERVICE_NAME
SERVICE_VERSION = get_settings().SERVICE_VERSION

CORS_ORIGINS = get_settings().CORS_ORIGINS

SGT_TIMEZONE = ZoneInfo("Asia/Singapore")

# AWS Cognito
COGNITO_USER_POOL_AUTHORITY = get_settings().COGNITO_USER_POOL_AUTHORITY
JWKS_KEYS_CACHE_EXPIRY = get_settings().JWKS_KEYS_CACHE_EXPIRY

# Cookie
COOKIE_KEY_ACCESS_TOKEN = get_settings().COOKIE_KEY_ACCESS_TOKEN
COOKIE_KEY_REFRESH_TOKEN = get_settings().COOKIE_KEY_REFRESH_TOKEN

# Topic MS
TOPIC_MS_BASE_URL = get_settings().TOPIC_MS_BASE_URL

# Agent-MS taxonomy thresholds (owned by agent-ms, not by Topic MS)
MERGE_SIMILARITY_THRESHOLD = 0.85  # passed as ?threshold= to /topics/similar
SPLIT_PERCENTILE = 90  # 90th percentile of /distribution counts (Gate 1)
SPLIT_ABSOLUTE_FLOOR = get_settings().SPLIT_ABSOLUTE_FLOOR  # Gate 1, env-tunable
SPLIT_COHERENCE_THRESHOLD = 0.55  # topic must score BELOW this to be split-worthy

# Self-scheduling (heartbeat) cadence bounds. HARD bounds, not suggestions:
# the agentic scheduler's proposed interval is always clamped into [MIN, MAX]
# before it is written, so a bad LLM verdict can never schedule a run minutes
# or weeks away.
SCHEDULE_MIN_INTERVAL_HOURS = 1
SCHEDULE_MAX_INTERVAL_HOURS = 48

# Bedrock (Claude reasoning nodes)
AWS_REGION = get_settings().AWS_REGION
BEDROCK_MODEL_ID = get_settings().BEDROCK_MODEL_ID
AWS_BEARER_TOKEN_BEDROCK = get_settings().AWS_BEARER_TOKEN_BEDROCK

# FastAPI
FASTAPI_DOCS_URL = (
    None if get_settings().FASTAPI_DOCS_URL == "" else get_settings().FASTAPI_DOCS_URL
)
FASTAPI_REDOC_URL = (
    None if get_settings().FASTAPI_REDOC_URL == "" else get_settings().FASTAPI_REDOC_URL
)
FASTAPI_ROOT_PATH = get_settings().FASTAPI_ROOT_PATH
FASTAPI_SERVERS_LIST = get_settings().FASTAPI_SERVERS_LIST
