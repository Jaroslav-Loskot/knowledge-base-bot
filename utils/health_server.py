"""Lightweight health-check HTTP server.

Runs on a separate port (``HEALTH_PORT``, default 8080) in a daemon thread.
Provides liveness, readiness, and metrics endpoints for monitoring.

Endpoints:
  - ``GET /health``  — Liveness probe. Always returns 200.
  - ``GET /ready``   — Readiness probe. Runs DB + LLM health checks.
  - ``GET /metrics`` — Prometheus-format metrics (when prometheus-client is installed).

Usage::

    from utils.health_server import start_health_server
    start_health_server()                       # uses default port from settings
    start_health_server(port=9090)              # override port
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

logger = logging.getLogger("kb.health_server")


# ---------------------------------------------------------------------------
# Readiness check registry
# ---------------------------------------------------------------------------
_readiness_checks: list[Callable[[], tuple[bool, str]]] = []


def register_readiness_check(fn: Callable[[], tuple[bool, str]]) -> None:
    """Register a readiness check function that returns (ok, message)."""
    _readiness_checks.append(fn)


# ---------------------------------------------------------------------------
# Endpoint handlers
# ---------------------------------------------------------------------------

async def _liveness(request: Request) -> JSONResponse:
    """Always returns 200 — the process is alive."""
    return JSONResponse({"status": "ok"})


async def _readiness(request: Request) -> JSONResponse:
    """Run all registered readiness checks; 200 if all pass, 503 otherwise."""
    if not _readiness_checks:
        # No checks registered — import defaults
        from .health import check_db_health, check_llm_health
        checks = {
            "database": check_db_health(),
            "llm": check_llm_health(),
        }
    else:
        checks = {}
        for fn in _readiness_checks:
            try:
                name = getattr(fn, "__name__", str(fn))
                ok, msg = fn()
                checks[name] = (ok, msg)
            except Exception as exc:
                name = getattr(fn, "__name__", str(fn))
                checks[name] = (False, str(exc))

    all_ok = all(ok for ok, _ in checks.values())
    body = {
        "status": "ok" if all_ok else "degraded",
        "checks": {name: {"ok": ok, "message": msg} for name, (ok, msg) in checks.items()},
    }
    return JSONResponse(body, status_code=200 if all_ok else 503)


async def _metrics(request: Request) -> Response:
    """Serve Prometheus metrics if prometheus-client is installed."""
    try:
        from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )
    except ImportError:
        return PlainTextResponse(
            "prometheus-client not installed", status_code=501
        )


# ---------------------------------------------------------------------------
# Starlette app
# ---------------------------------------------------------------------------

_app = Starlette(
    routes=[
        Route("/health", _liveness, methods=["GET"]),
        Route("/ready", _readiness, methods=["GET"]),
        Route("/metrics", _metrics, methods=["GET"]),
    ],
)


# ---------------------------------------------------------------------------
# Server startup
# ---------------------------------------------------------------------------

_started = False
_start_lock = threading.Lock()


def start_health_server(port: int | None = None) -> None:
    """Start the health server in a daemon thread (idempotent).

    Args:
        port: Port to listen on. Falls back to ``settings.health_port``.
    """
    global _started
    with _start_lock:
        if _started:
            return
        _started = True

    if port is None:
        try:
            from .settings import get_settings
            port = get_settings().health_port
        except Exception:
            port = 8080

    def _run() -> None:
        import uvicorn
        uvicorn.run(
            _app,
            host="0.0.0.0",
            port=port,
            log_level="warning",
        )

    t = threading.Thread(target=_run, daemon=True, name="health-server")
    t.start()
    logger.info("Health server started on port %d", port)
