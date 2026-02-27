"""Shared LLM utility functions.

Robust JSON extraction from LLM output, and convenience wrappers
for LLM calls that return structured data.
"""

from __future__ import annotations

import json
from typing import Any

from .client import chat_completion


def extract_json(raw: str) -> Any:
    """Extract JSON from LLM output, stripping markdown fences if present.

    LLMs frequently wrap JSON in ```json ... ``` fences even when
    instructed not to. This function handles that robustly:

    1. Strip markdown code fences.
    2. Try ``json.loads`` on the stripped text.
    3. Fallback: scan for the first ``{`` or ``[`` and parse from there.

    Raises ``ValueError`` if no valid JSON can be found.
    """
    cleaned = raw.strip()

    # Strip markdown code fences
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    # Try to parse directly
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: find first { or [ and parse from there
    for i, ch in enumerate(cleaned):
        if ch in ("{", "["):
            try:
                return json.loads(cleaned[i:])
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract JSON from LLM output: {cleaned[:200]}")


_REWRITE_SYSTEM_PROMPT = """\
You are a search query optimizer for a technical support knowledge base.
Your task is to rewrite the user's query to improve semantic search results.

Rules:
1. Expand common acronyms and abbreviations (e.g. "k8s" -> "Kubernetes",
   "OOM" -> "out of memory").
2. Fix obvious typos.
3. Add 1-2 relevant synonyms or related terms in parentheses.
4. Rephrase questions into descriptive statements that would match a
   knowledge base article about the topic.
5. Keep the rewritten query concise (1-3 sentences max).
6. Return ONLY the rewritten query text. No explanation, no quotes,
   no JSON, no markdown.\
"""


def rewrite_search_query(query: str) -> str:
    """Rewrite a search query using an LLM for better embedding match.

    Expands acronyms, fixes typos, adds synonyms, and rephrases
    for improved semantic similarity with knowledge base content.

    Falls back to the original query on any failure.
    """
    import logging

    if not query or not query.strip():
        return query

    try:
        rewritten = chat_completion(
            user_prompt=query.strip(),
            system_prompt=_REWRITE_SYSTEM_PROMPT,
            temperature=0,
            max_tokens=256,
        )
        rewritten = rewritten.strip()
        if rewritten:
            return rewritten
    except Exception:
        logging.getLogger("kb.llm_utils").warning(
            "Query rewrite failed, using original query", exc_info=True,
        )

    return query.strip()


def llm_json_call(
    user_prompt: str,
    system_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    model: str | None = None,
) -> dict | list:
    """Call the LLM and parse the response as JSON.

    Raises ``ValueError`` if the response cannot be parsed as JSON.
    """
    raw_output = chat_completion(
        model=model,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return extract_json(raw_output)
