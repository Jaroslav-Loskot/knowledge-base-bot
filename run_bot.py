"""Entry point for the Slack Socket Mode bot.

Starts a long-running process that:
  - Auto-responds to new messages in watched channels (Feature 9)
  - Auto-ingests threads after a debounce delay (Feature 10)

Requires SLACK_BOT_TOKEN and SLACK_APP_TOKEN in .env.

Usage:
    uv run python run_bot.py
"""

from utils.logging_config import setup_logging

setup_logging()

from utils.health_server import start_health_server

start_health_server()

from utils.slack_bot import run_bot

run_bot()
