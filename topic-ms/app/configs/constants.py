# contain constant variable, should be in all CAPS e.g. ACCESS_TOKEN

from zoneinfo import ZoneInfo

from app.configs.settings import get_settings

DEPLOYMENT_ENV = get_settings().DEPLOYMENT_ENV
SERVICE_NAME = get_settings().SERVICE_NAME
SERVICE_VERSION = get_settings().SERVICE_VERSION

CORS_ORIGINS = get_settings().CORS_ORIGINS

SGT_TIMEZONE = ZoneInfo("Asia/Singapore")

# MongoDB
MONGO_URI = get_settings().MONGO_URI
MONGO_DB_NAME = get_settings().MONGO_DB_NAME

# RabbitMQ
RABBITMQ_URL = get_settings().RABBITMQ_URL
RABBITMQ_ARTICLE_QUEUE = get_settings().RABBITMQ_ARTICLE_QUEUE

# AWS Cognito
COGNITO_USER_POOL_AUTHORITY = get_settings().COGNITO_USER_POOL_AUTHORITY
JWKS_KEYS_CACHE_EXPIRY = get_settings().JWKS_KEYS_CACHE_EXPIRY

# Cookie
COOKIE_KEY_ACCESS_TOKEN = get_settings().COOKIE_KEY_ACCESS_TOKEN
COOKIE_KEY_REFRESH_TOKEN = get_settings().COOKIE_KEY_REFRESH_TOKEN

# FastAPI
FASTAPI_DOCS_URL = (
    None if get_settings().FASTAPI_DOCS_URL == "" else get_settings().FASTAPI_DOCS_URL
)
FASTAPI_REDOC_URL = (
    None if get_settings().FASTAPI_REDOC_URL == "" else get_settings().FASTAPI_REDOC_URL
)
FASTAPI_ROOT_PATH = get_settings().FASTAPI_ROOT_PATH
FASTAPI_SERVERS_LIST = get_settings().FASTAPI_SERVERS_LIST
