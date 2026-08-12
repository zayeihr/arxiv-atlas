import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace

from app.configs.constants import (
    COOKIE_KEY_REFRESH_TOKEN,
    CORS_ORIGINS,
    DEPLOYMENT_ENV,
    FASTAPI_DOCS_URL,
    FASTAPI_REDOC_URL,
    FASTAPI_ROOT_PATH,
    FASTAPI_SERVERS_LIST,
    SERVICE_NAME,
    SERVICE_VERSION,
)
from app.configs.database import close_db, init_db
from app.configs.rabbitmq import close_consumer, init_consumer
from app.controllers import article_v1, item_v1, proposal_v1, system, topic_v1
from app.utils.exception_handler import add_exception_handler
from app.utils.logger_util import log_request_info, setup_logger

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Setup logging before conflict with any other 3rd party library
    setup_logger()

    logger.info(f"Starting up {SERVICE_NAME} - {DEPLOYMENT_ENV}")
    await init_db()
    await init_consumer()
    yield
    await close_consumer()
    await close_db()
    logger.info(f"Shutting down {SERVICE_NAME} - {DEPLOYMENT_ENV}")


tags_metadata = [
    {"name": "system", "description": "System endpoints"},
    {"name": "sample", "description": "Sample endpoints"},
    {"name": "topics", "description": "Topic taxonomy / cold-start endpoints"},
    {"name": "proposals", "description": "Agent MS merge/split proposal endpoints"},
    {
        "name": "articles",
        "description": "Article provenance / agent-schedule endpoints",
    },
]

servers_list = []
for server_url in FASTAPI_SERVERS_LIST:
    servers_list.append(
        {"url": server_url, "description": f"{DEPLOYMENT_ENV} environment"}
    )


app = FastAPI(
    title=f"AEN {SERVICE_NAME}",
    description=f"✨ Welcome to AEN {SERVICE_NAME} ✨",
    openapi_tags=tags_metadata,
    lifespan=lifespan,
    docs_url=FASTAPI_DOCS_URL,
    redoc_url=FASTAPI_REDOC_URL,
    root_path=FASTAPI_ROOT_PATH,
    root_path_in_servers=False,
    servers=servers_list,
)
app.openapi_version = "3.0.0"
app.version = SERVICE_VERSION


REQUEST_LOGGER = Depends(log_request_info)

app.include_router(
    system.router,
    tags=["system"],
)
app.include_router(
    item_v1.router,
    prefix="/v1",
    tags=["sample"],
    dependencies=[REQUEST_LOGGER],
)
app.include_router(
    topic_v1.router,
    prefix="/v1",
    tags=["topics"],
    dependencies=[REQUEST_LOGGER],
)
app.include_router(
    proposal_v1.router,
    prefix="/v1",
    tags=["proposals"],
    dependencies=[REQUEST_LOGGER],
)
app.include_router(
    article_v1.router,
    prefix="/v1",
    tags=["articles"],
    dependencies=[REQUEST_LOGGER],
)


@app.middleware("http")
async def process_jwt_token(request: Request, call_next):
    from app.configs.contextvars import access_token as ctx_access_token
    from app.configs.contextvars import access_token_claims as ctx_access_token_claims
    from app.configs.contextvars import refresh_token as ctx_refresh_token

    cookie_refresh_token = request.cookies.get(COOKIE_KEY_REFRESH_TOKEN)
    if cookie_refresh_token:
        ctx_refresh_token.set(cookie_refresh_token)

    # do something before request is passed
    response = await call_next(request)
    # do something before response is returned

    ctx_access_token.set(None)
    ctx_access_token_claims.set(None)
    ctx_refresh_token.set(None)

    return response


# IMPORTANT: order of middleware matter must only add CORS middleware last
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


add_exception_handler(app=app, trace=trace)
