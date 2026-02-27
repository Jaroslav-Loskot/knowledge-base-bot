"""Tests for query rewrite and JSON extraction utilities."""

import json
from unittest.mock import patch

from utils.llm_utils import extract_json, rewrite_search_query


# ---------------------------------------------------------------------------
# extract_json tests
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_plain_json_object(self):
        assert extract_json('{"key": "value"}') == {"key": "value"}

    def test_plain_json_array(self):
        assert extract_json('[1, 2, 3]') == [1, 2, 3]

    def test_markdown_fenced_json(self):
        raw = '```json\n{"key": "value"}\n```'
        assert extract_json(raw) == {"key": "value"}

    def test_markdown_fenced_without_lang(self):
        raw = '```\n{"key": "value"}\n```'
        assert extract_json(raw) == {"key": "value"}

    def test_json_with_leading_text(self):
        raw = 'Here is the result: {"key": "value"}'
        assert extract_json(raw) == {"key": "value"}

    def test_json_with_surrounding_whitespace(self):
        raw = '  \n  {"key": "value"}  \n  '
        assert extract_json(raw) == {"key": "value"}

    def test_invalid_json_raises(self):
        try:
            extract_json("not json at all")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_nested_json(self):
        data = {"outer": {"inner": [1, 2]}}
        assert extract_json(json.dumps(data)) == data


# ---------------------------------------------------------------------------
# rewrite_search_query tests
# ---------------------------------------------------------------------------

class TestRewriteSearchQuery:
    @patch("utils.llm_utils.chat_completion")
    def test_returns_rewritten_query(self, mock_chat):
        mock_chat.return_value = "Kubernetes out of memory error troubleshooting"
        result = rewrite_search_query("k8s OOM")
        assert result == "Kubernetes out of memory error troubleshooting"
        mock_chat.assert_called_once()

    @patch("utils.llm_utils.chat_completion")
    def test_falls_back_on_exception(self, mock_chat):
        mock_chat.side_effect = RuntimeError("LLM down")
        result = rewrite_search_query("k8s OOM")
        assert result == "k8s OOM"

    @patch("utils.llm_utils.chat_completion")
    def test_falls_back_on_empty_response(self, mock_chat):
        mock_chat.return_value = "   "
        result = rewrite_search_query("k8s OOM")
        assert result == "k8s OOM"

    def test_empty_query_passthrough(self):
        assert rewrite_search_query("") == ""
        assert rewrite_search_query("   ") == "   "

    @patch("utils.llm_utils.chat_completion")
    def test_strips_whitespace(self, mock_chat):
        mock_chat.return_value = "  rewritten query  "
        result = rewrite_search_query("original")
        assert result == "rewritten query"
