"""Health check utilities and circuit breaker for external dependencies.

Provides a lightweight circuit breaker that prevents flooding a down
service with requests, and health check functions for the DB and LLM.
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Any

logger = logging.getLogger("kb.health")


class CircuitState(Enum):
    CLOSED = "closed"          # normal operation
    OPEN = "open"              # service is down, reject requests
    HALF_OPEN = "half_open"    # testing if service recovered


class CircuitBreaker:
    """Simple circuit breaker for an external dependency.

    Usage::

        breaker = CircuitBreaker("llm", failure_threshold=3, recovery_timeout=60)

        if not breaker.allow_request():
            return "Service temporarily unavailable"

        try:
            result = call_external_service()
            breaker.record_success()
        except Exception:
            breaker.record_failure()
            raise
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                    self._state = CircuitState.HALF_OPEN
                    logger.info("Circuit breaker '%s': OPEN -> HALF_OPEN", self.name)
            return self._state

    def allow_request(self) -> bool:
        """Return True if a request should be attempted."""
        current_state = self.state
        if current_state == CircuitState.CLOSED:
            return True
        if current_state == CircuitState.HALF_OPEN:
            return True  # allow one test request
        return False  # OPEN

    def record_success(self) -> None:
        """Record a successful request. Resets the circuit to CLOSED."""
        with self._lock:
            if self._state != CircuitState.CLOSED:
                logger.info(
                    "Circuit breaker '%s': %s -> CLOSED (success)",
                    self.name, self._state.value,
                )
            self._failure_count = 0
            self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a failed request. May open the circuit."""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()
            if self._failure_count >= self.failure_threshold:
                if self._state != CircuitState.OPEN:
                    logger.warning(
                        "Circuit breaker '%s': %s -> OPEN after %d failures",
                        self.name, self._state.value, self._failure_count,
                    )
                self._state = CircuitState.OPEN


# ---------------------------------------------------------------------------
# Module-level circuit breakers (shared across the process)
# ---------------------------------------------------------------------------

def _create_breakers() -> tuple[CircuitBreaker, CircuitBreaker]:
    """Create circuit breakers with settings-based configuration."""
    try:
        from .settings import get_settings
        s = get_settings()
        threshold = s.circuit_breaker_failure_threshold
        timeout = s.circuit_breaker_recovery_timeout
    except Exception:
        threshold = 3
        timeout = 60

    return (
        CircuitBreaker("database", failure_threshold=threshold, recovery_timeout=timeout),
        CircuitBreaker("llm", failure_threshold=threshold, recovery_timeout=timeout),
    )


_db_breaker, _llm_breaker = _create_breakers()


def get_db_breaker() -> CircuitBreaker:
    return _db_breaker


def get_llm_breaker() -> CircuitBreaker:
    return _llm_breaker


# ---------------------------------------------------------------------------
# Health checks
# ---------------------------------------------------------------------------

def check_db_health() -> tuple[bool, str]:
    """Quick health check for database connectivity."""
    try:
        from .db import get_db_client
        db = get_db_client()
        db.select("kb_metadata", columns="key", limit=1)
        _db_breaker.record_success()
        return True, "Database is reachable"
    except Exception as exc:
        _db_breaker.record_failure()
        return False, f"Database unreachable: {exc}"


def check_llm_health() -> tuple[bool, str]:
    """Quick health check for LLM/embedding service."""
    try:
        from .client import get_embedding
        get_embedding(text="health check")
        _llm_breaker.record_success()
        return True, "LLM service is reachable"
    except Exception as exc:
        _llm_breaker.record_failure()
        return False, f"LLM service unreachable: {exc}"


def check_all_health() -> dict[str, tuple[bool, str]]:
    """Run all health checks."""
    return {
        "database": check_db_health(),
        "llm": check_llm_health(),
    }
