"""Optional Phoenix spans for the CLI and its provider calls."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union
from uuid import uuid4

if TYPE_CHECKING:
    from opentelemetry.trace import Span, Tracer


@dataclass(frozen=True)
class _TraceSession:
    tracer: "Tracer"
    session_id: str
    provider: str
    model: str


_session: ContextVar[Optional[_TraceSession]] = ContextVar("phoenix_session", default=None)


@contextmanager
def configure_tracing(provider: str, model: str) -> Iterator[None]:
    """Enable tracing for one CLI session and flush its spans on exit."""
    try:
        from phoenix.otel import register
    except ImportError as error:
        raise RuntimeError(
            "Phoenix tracing requires arize-phoenix-otel. Install it with "
            "'python -m pip install arize-phoenix-otel'."
        ) from error

    tracer_provider = register(
        project_name=os.getenv("PHOENIX_PROJECT") or os.getenv("PHOENIX_PROJECT_NAME") or "trace1",
        protocol="http/protobuf",
        batch=True,
        set_global_tracer_provider=False,
    )
    session = _TraceSession(tracer_provider.get_tracer(__name__), uuid4().hex, provider, model)
    token = _session.set(session)
    try:
        yield
    finally:
        _session.reset(token)
        tracer_provider.shutdown()


def mark_failed(span: "Span") -> None:
    """Record failure without exporting an exception message or stack trace."""
    from opentelemetry.trace import StatusCode

    span.set_status(StatusCode.ERROR)


def set_span_value(span: Optional["Span"], direction: str, value: object) -> None:
    """Write an OpenInference input or output value with its MIME type."""
    if span is not None:
        if isinstance(value, str):
            mime_type = "text/plain"
        else:
            try:
                value = json.dumps(value)
            except (TypeError, ValueError, RecursionError):
                value = "null"
            mime_type = "application/json"
        span.set_attribute(f"{direction}.value", value)
        span.set_attribute(f"{direction}.mime_type", mime_type)


@contextmanager
def trace_span(
    name: str,
    kind: str,
    attributes: Optional[dict[str, Union[str, int, bool]]] = None,
    *,
    input_value: object = None,
) -> Iterator[Optional["Span"]]:
    """Time an operation and record its input and output when tracing is enabled."""
    session = _session.get()
    if session is None:
        yield None
        return

    with session.tracer.start_as_current_span(
        name,
        attributes={
            "openinference.span.kind": kind,
            "session.id": session.session_id,
            "harness.provider": session.provider,
            "harness.model": session.model,
            **(attributes or {}),
        },
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            set_span_value(span, "input", input_value)
            set_span_value(span, "output", None)
            yield span
        except Exception:
            mark_failed(span)
            raise
