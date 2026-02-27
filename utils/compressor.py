"""Chat history compressor middleware.

Transparently compresses conversation history before forwarding to
``chat_completion()``.  When the estimated token count for the full
message payload exceeds a configurable trigger threshold, older history
messages are LLM-summarised into a single condensed message while the
most recent messages are kept verbatim.

Usage::

    from pile_of_information.compressor import chat_completion_compressed

    response = chat_completion_compressed(
        user_prompt="What did we decide?",
        system_prompt="You are a helpful assistant.",
        history=long_history,          # auto-compressed if too long
    )
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from .client import chat_completion

logger = logging.getLogger("pile_of_information.compressor")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CompressionConfig:
    """Configuration for the history compressor.

    Values resolve in order: explicit parameter → environment variable → default.
    """

    #: Maximum tokens for the full context (system + history + user).
    #: Falls back to ``LITELLM_COMPRESSOR_TOKEN_LIMIT`` env var, then 100 000.
    token_limit: int | None = None

    #: Fraction of *token_limit* that triggers compression (0.0–1.0).
    trigger_threshold: float = 0.75

    #: Target size for the compressed history as fraction of *token_limit*.
    compression_target: float = 0.25

    #: Number of most-recent messages to keep uncompressed.
    keep_recent: int = 6

    #: Model for the summarisation call.
    #: Falls back to ``LITELLM_COMPRESSOR_MODEL`` env var, then ``LITELLM_MODEL``.
    compression_model: str | None = None

    #: Temperature for summarisation.
    compression_temperature: float = 0.1

    #: Max tokens the summarisation response may use.
    compression_max_tokens: int = 2048

    def get_token_limit(self) -> int:
        if self.token_limit is not None:
            return self.token_limit
        from .settings import get_settings
        s = get_settings()
        if s.litellm_compressor_token_limit is not None:
            return s.litellm_compressor_token_limit
        return 100_000

    def get_compression_model(self) -> str | None:
        if self.compression_model is not None:
            return self.compression_model
        from .settings import get_settings
        return get_settings().litellm_compressor_model


_default_config = CompressionConfig()


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Approximate token count (1 token ≈ 4 characters)."""
    return len(text) // 4


def estimate_messages_tokens(messages: list[dict]) -> int:
    """Estimate total tokens across a list of chat messages."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += estimate_tokens(block.get("text", ""))
                elif isinstance(block, dict) and block.get("type") == "image_url":
                    total += 85  # rough image constant
    return total


# ---------------------------------------------------------------------------
# Compression prompt
# ---------------------------------------------------------------------------

_COMPRESSION_SYSTEM_PROMPT = """\
You are a conversation summariser. You receive a transcript of a \
multi-turn conversation between a user and an assistant and produce a \
concise, information-dense summary.

## Rules

1. Preserve ALL key facts: names, dates, numbers, decisions, action items, \
code snippets, file paths, technical details, and commitments.
2. Preserve chronological order of topics discussed.
3. Note which topics were resolved vs. still open.
4. Write in third person past tense.
5. Target approximately {target_tokens} tokens (~{target_chars} characters).
6. Return ONLY the summary text. No headers, no bullet points, no \
markdown, no JSON, no code fences, no commentary.\
"""


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def _format_messages_for_summary(messages: list[dict[str, str]]) -> str:
    """Format message dicts into a readable transcript for the summariser."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif isinstance(block, dict) and block.get("type") == "image_url":
                    parts.append("[image]")
            content = " ".join(parts)
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _summarise(
    conversation_text: str,
    target_tokens: int,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
) -> str:
    """Call the LLM to summarise a conversation transcript."""
    target_chars = target_tokens * 4

    system_prompt = _COMPRESSION_SYSTEM_PROMPT.format(
        target_tokens=target_tokens,
        target_chars=target_chars,
    )

    summary = chat_completion(
        model=model,
        user_prompt=conversation_text,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return summary.strip()


def compress_history(
    history: list[dict[str, str]],
    config: CompressionConfig | None = None,
) -> list[dict[str, str]]:
    """Compress a chat history using LLM summarisation.

    Splits *history* into two parts:

    1. **Old messages** — everything except the last ``keep_recent``.
       These are LLM-summarised into one condensed message.
    2. **Recent messages** — the last ``keep_recent`` messages, kept verbatim.

    Returns a new list: ``[summary_message] + recent_messages``.
    """
    cfg = config or _default_config

    if len(history) <= cfg.keep_recent:
        return history

    old_messages = history[: -cfg.keep_recent]
    recent_messages = history[-cfg.keep_recent:]

    target_tokens = int(cfg.get_token_limit() * cfg.compression_target)
    conversation_text = _format_messages_for_summary(old_messages)

    summary = _summarise(
        conversation_text,
        target_tokens=target_tokens,
        model=cfg.get_compression_model(),
        temperature=cfg.compression_temperature,
        max_tokens=cfg.compression_max_tokens,
    )

    summary_message: dict[str, str] = {
        "role": "system",
        "content": (
            "[Conversation Summary]\n"
            "The following is a summary of the earlier conversation:\n\n"
            f"{summary}"
        ),
    }

    return [summary_message] + recent_messages


def _maybe_compress(
    history: list[dict[str, str]],
    system_prompt: str | None,
    user_prompt: str,
    config: CompressionConfig,
) -> list[dict[str, str]]:
    """Compress *history* if estimated tokens exceed the trigger threshold."""
    mock_messages: list[dict] = []
    if system_prompt:
        mock_messages.append({"role": "system", "content": system_prompt})
    mock_messages.extend(history)
    mock_messages.append({"role": "user", "content": user_prompt})

    total_tokens = estimate_messages_tokens(mock_messages)
    trigger = int(config.get_token_limit() * config.trigger_threshold)

    if total_tokens <= trigger:
        logger.debug(
            "No compression needed: %d tokens <= %d trigger",
            total_tokens,
            trigger,
        )
        return history

    logger.info(
        "Compression triggered: %d est. tokens > %d trigger. "
        "Compressing %d messages (keeping last %d).",
        total_tokens,
        trigger,
        len(history),
        config.keep_recent,
    )

    try:
        return compress_history(history, config)
    except Exception as exc:
        logger.warning(
            "History compression failed, proceeding uncompressed: %s", exc
        )
        return history


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

def chat_completion_compressed(
    model: str | None = None,
    user_prompt: str = "",
    system_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
    images: str | list[str] | None = None,
    temperature: float = 0.7,
    max_tokens: int | None = None,
    compression_config: CompressionConfig | None = None,
    **kwargs: Any,
) -> str:
    """Drop-in replacement for ``chat_completion()`` with auto-compression.

    Identical to :func:`~pile_of_information.client.chat_completion` except
    that when the estimated token count for the full payload exceeds the
    trigger threshold, older history messages are LLM-summarised before the
    main call proceeds.

    Parameters
    ----------
    compression_config : CompressionConfig, optional
        Override compression settings.  Uses module defaults when ``None``.

    All other parameters are forwarded to ``chat_completion()`` unchanged.
    """
    cfg = compression_config or _default_config

    if history:
        history = _maybe_compress(
            history=history,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            config=cfg,
        )

    return chat_completion(
        model=model,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        history=history,
        images=images,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
