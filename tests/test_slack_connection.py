"""Integration tests for Slack connection.

These tests verify that the Slack client can connect and authenticate
against the Slack API. They require a valid SLACK_BOT_TOKEN in .env.

Run with: uv run pytest tests/test_slack_connection.py -v
"""

import pytest
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from utils.settings import get_settings
from utils.slack import get_slack_client


@pytest.fixture
def settings():
    return get_settings()


def test_settings_have_slack_config(settings):
    """Verify that SLACK_BOT_TOKEN is loaded from .env."""
    assert settings.slack_bot_token, "SLACK_BOT_TOKEN is not set in .env"


def test_slack_client_creation(settings):
    """Verify that a Slack WebClient can be instantiated."""
    client = get_slack_client()
    assert isinstance(client, WebClient)


def test_slack_auth_test():
    """Verify the bot token is valid by calling auth.test.

    This is the standard Slack API method to verify credentials.
    Returns bot identity info if the token is valid.
    """
    client = get_slack_client()
    response = client.auth_test()

    assert response["ok"] is True, f"Slack auth.test failed: {response}"
    assert "bot_id" in response or "user_id" in response
    # Print identity for debugging
    print(f"  Authenticated as: {response.get('user', 'N/A')}")
    print(f"  Team: {response.get('team', 'N/A')}")


def test_slack_can_list_channels():
    """Verify the bot can list channels (requires channels:read scope)."""
    client = get_slack_client()
    try:
        response = client.conversations_list(limit=1, types="public_channel")
        assert response["ok"] is True
        # We just need to confirm the API call succeeds, not that channels exist
        assert "channels" in response
    except SlackApiError as e:
        if "missing_scope" in str(e):
            pytest.skip("Bot token lacks channels:read scope")
        raise
