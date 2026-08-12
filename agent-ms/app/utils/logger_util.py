import functools
import json
import logging
from typing import Any, Callable  # noqa: UP035

from fastapi import Request
from opentelemetry import trace

logger = logging.getLogger(__name__)

tracer = trace.get_tracer(__name__)


def setup_logger():
    """
    Set up the root logger and instrument it for OpenTelemetry.
    """
    # logging.getLogger(
    #     "uvicorn.access"
    # ).disabled = True  # Disables fastapi default request logs
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(asctime)s | %(filename)s:%(lineno)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )


async def log_request_info(request: Request) -> None:
    """Logs information from fired HTTP requests.

    Args:
        request (Request): HTTP request
    """
    path_url = request.url.path
    http_method = request.method
    path_params = request.path_params
    query_params = request.query_params

    if http_method == "GET":
        logger.info(
            f"{http_method} - {path_url} - path_params: {path_params} - query_params: {query_params}",  # noqa: E501
        )
    else:
        logger.info(
            f"{http_method} - {path_url} - path_params: {path_params}",
        )

    # --- OpenTelemetry Instrumentation (Request Processing) ---
    current_span = trace.get_current_span()
    if current_span.is_recording():
        current_span.set_attribute("http.params.path", json.dumps(dict(path_params)))
        current_span.set_attribute("http.params.query", json.dumps(dict(query_params)))
        req_body_bytes = await request.body()
        current_span.set_attribute("http.params.body", req_body_bytes.decode("utf-8"))
    # -------------------------------------


def logger_wraps(
    *,
    exclude_kwargs: list[str] = None,
    entry: bool = True,
    exit: bool = True,
    level: str = "INFO",
) -> Callable:
    """
    A decorator that logs the entry and exit of a function using the standard logging library. Logs the method
    parameters and output by default.

    Args:
        exclude_kwargs (list[str], optional): A list of keyword argument names to exclude from logs. Defaults to None.
        entry (bool, optional): If True, logs function entry with arguments. Defaults to True.
        exit (bool, optional): If True, logs function exit. Defaults to True.
        level (str, optional): Return logs based on the given level. A possible use case
        is to store the logs into the log file but not display onto the console by
        setting the level to "TRACE". Defaults to "INFO".

    Returns:
        Callable: The decorated function.
    """  # noqa: E501
    if exclude_kwargs is None:
        exclude_kwargs = []

    def wrapper(func: Callable) -> Callable:
        func_name = func.__name__

        full_otel_span_name = f"{func.__module__}.{func_name}"

        decorator_logger = logging.getLogger(func.__module__ + "." + func_name)

        # Get the numeric logging level from the string
        numeric_level = getattr(logging, level.upper(), logging.INFO)
        if not isinstance(numeric_level, int):
            raise ValueError(f"Invalid log level: {level}")

        @functools.wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with tracer.start_as_current_span(full_otel_span_name) as otel_span:
                if entry:
                    # Filter out excluded keyword arguments before logging
                    logged_kwargs = {
                        k: v for k, v in kwargs.items() if k not in exclude_kwargs
                    }

                    for k, v in logged_kwargs.items():
                        otel_span.set_attribute(f"fn.arg.{k}", str(v))

                    decorator_logger.log(
                        numeric_level,
                        f"ENTER: {func_name} (args={args}, kwargs={logged_kwargs})",
                    )

                result = func(*args, **kwargs)

                if exit:
                    decorator_logger.log(numeric_level, f"EXIT: {func_name}")

                return result

        return wrapped

    return wrapper
