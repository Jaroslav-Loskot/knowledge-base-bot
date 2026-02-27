"""Integration tests for Supabase DB connection.

These tests verify that the Supabase client can connect and perform
basic operations against the configured instance. They require valid
SUPABASE_URL and SUPABASE_SERVICE_KEY in .env.

Run with: uv run pytest tests/test_supabase_connection.py -v
"""

import pytest

from utils.db import SupabaseDB, get_db_client
from utils.settings import get_settings


@pytest.fixture
def settings():
    return get_settings()


def test_settings_have_supabase_config(settings):
    """Verify that Supabase URL and key are loaded from .env."""
    assert settings.supabase_url, "SUPABASE_URL is not set in .env"
    assert settings.supabase_service_key, "SUPABASE_SERVICE_KEY is not set in .env"


def test_supabase_client_creation(settings):
    """Verify that a SupabaseDB client can be instantiated."""
    db = get_db_client()
    assert isinstance(db, SupabaseDB)
    assert db.client is not None


def test_supabase_connection_health(settings):
    """Verify connectivity by querying a Supabase system endpoint.

    Uses the underlying REST client to hit the Supabase health endpoint.
    This validates that the URL is reachable and the key is accepted.
    """
    db = get_db_client()
    # Attempt a select on a non-existent table — we expect either
    # an empty result or a "relation does not exist" error, but NOT
    # a connection/auth failure.
    try:
        result = db.select("_test_connection_ping", limit=1)
        # If this table somehow exists, that's fine too
        assert isinstance(result, list)
    except Exception as e:
        error_msg = str(e).lower()
        # These errors mean we connected and authenticated successfully,
        # but the table doesn't exist — which is expected.
        assert any(
            phrase in error_msg
            for phrase in [
                "does not exist", "not found", "relation",
                "404", "42p01", "pgrst205", "could not find",
                "schema cache",
            ]
        ), f"Unexpected error (possible auth/connection failure): {e}"
