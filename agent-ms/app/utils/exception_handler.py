import logging

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from httpx import HTTPError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.models.Error import ErrorResponse

logger = logging.getLogger(__name__)


def add_exception_handler(app: FastAPI, trace):
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        error_response = ErrorResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error=f"{type(exc).__name__}",
            message=exc.__str__(),
            path=request.url.path,
        )

        logger.error(error_response.__dict__)
        span = trace.get_current_span()
        span.set_attribute("event_key", "event_value")
        span.record_exception(exc)

        return JSONResponse(
            status_code=error_response.status_code,
            content=jsonable_encoder(error_response),
        )

    @app.exception_handler(HTTPError)
    async def httpx_http_exception_error(
        request: Request, exc: HTTPError
    ) -> JSONResponse:
        error_response = ErrorResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            error=f"{type(exc).__name__}",
            message=exc.__str__(),
            path=request.url.path,
        )

        logger.error(error_response.__dict__)
        span = trace.get_current_span()
        span.set_attribute("event_key", "event_value")
        span.record_exception(exc)

        return JSONResponse(
            status_code=error_response.status_code,
            content=jsonable_encoder(error_response),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        error_response = ErrorResponse(
            status_code=exc.status_code,
            error=f"{type(exc).__name__}",
            message=exc.detail,
            path=request.url.path,
        )

        logger.error(error_response.__dict__)
        span = trace.get_current_span()
        span.set_attribute("event_key", "event_value")
        span.record_exception(exc)

        return JSONResponse(
            status_code=error_response.status_code,
            content=jsonable_encoder(error_response),
        )

    @app.exception_handler(Exception)
    async def base_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        error_response = ErrorResponse(
            error=f"Internal server error: {type(exc).__name__}",
            message=exc.__str__(),
            path=request.url.path,
        )

        logger.error(error_response.__dict__)
        span = trace.get_current_span()
        span.set_attribute("event_key", "event_value")
        span.record_exception(exc)

        return JSONResponse(
            status_code=error_response.status_code,
            content=jsonable_encoder(error_response),
        )
