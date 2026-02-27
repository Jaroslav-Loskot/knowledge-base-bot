"""Tests for Confluence pipeline utilities.

These are unit tests for the chunking logic and HTML-to-text conversion.
They do NOT require Confluence API access or a database.

Run with: uv run pytest tests/test_confluence_pipeline.py -v
"""

import pytest

from unittest.mock import patch

from utils.confluence import html_to_plain_text, extract_sections, extract_page_id_from_url, build_page_path
from utils.confluence_pipeline import chunk_page, compute_content_hash, embed_chunk, render_ascii_tree


# ---------------------------------------------------------------------------
# html_to_plain_text
# ---------------------------------------------------------------------------

class TestHtmlToPlainText:
    def test_empty_input(self):
        assert html_to_plain_text("") == ""

    def test_plain_text_passthrough(self):
        assert html_to_plain_text("Hello world") == "Hello world"

    def test_headings(self):
        html = "<h1>Title</h1><p>Body text.</p>"
        result = html_to_plain_text(html)
        assert "# Title" in result
        assert "Body text." in result

    def test_h2_heading(self):
        html = "<h2>Section</h2><p>Content here.</p>"
        result = html_to_plain_text(html)
        assert "## Section" in result
        assert "Content here." in result

    def test_list_items(self):
        html = "<ul><li>Item 1</li><li>Item 2</li></ul>"
        result = html_to_plain_text(html)
        assert "- Item 1" in result
        assert "- Item 2" in result

    def test_code_block(self):
        html = "<code>print('hello')</code>"
        result = html_to_plain_text(html)
        assert "print('hello')" in result
        assert "```" in result

    def test_table_cells(self):
        html = "<table><tr><td>A</td><td>B</td></tr></table>"
        result = html_to_plain_text(html)
        assert "A" in result
        assert "B" in result

    def test_br_tags(self):
        html = "Line 1<br/>Line 2"
        result = html_to_plain_text(html)
        assert "Line 1" in result
        assert "Line 2" in result

    def test_nested_html(self):
        html = "<p>This is <strong>bold</strong> and <em>italic</em>.</p>"
        result = html_to_plain_text(html)
        assert "bold" in result
        assert "italic" in result

    def test_html_entities(self):
        html = "<p>A &amp; B &lt; C</p>"
        result = html_to_plain_text(html)
        assert "A & B < C" in result


# ---------------------------------------------------------------------------
# extract_sections
# ---------------------------------------------------------------------------

class TestExtractSections:
    def test_empty_input(self):
        assert extract_sections("") == []

    def test_no_headings(self):
        text = "Just some plain text without any headings."
        sections = extract_sections(text)
        assert len(sections) == 1
        assert sections[0]["heading"] == "Introduction"
        assert "plain text" in sections[0]["body"]

    def test_single_heading(self):
        text = "## Setup\nInstall the package."
        sections = extract_sections(text)
        assert len(sections) == 1
        assert sections[0]["heading"] == "Setup"
        assert "Install" in sections[0]["body"]

    def test_multiple_headings(self):
        text = "## Intro\nHello.\n\n## Config\nSet up config.\n\n## Deploy\nDeploy it."
        sections = extract_sections(text)
        assert len(sections) == 3
        assert sections[0]["heading"] == "Intro"
        assert sections[1]["heading"] == "Config"
        assert sections[2]["heading"] == "Deploy"

    def test_preamble_before_first_heading(self):
        text = "Some preamble text.\n\n## First Section\nContent."
        sections = extract_sections(text)
        assert len(sections) == 2
        assert sections[0]["heading"] == "Introduction"
        assert "preamble" in sections[0]["body"]
        assert sections[1]["heading"] == "First Section"


# ---------------------------------------------------------------------------
# chunk_page
# ---------------------------------------------------------------------------

class TestChunkPage:
    def test_empty_sections(self):
        assert chunk_page([]) == []

    def test_single_small_section(self):
        sections = [{"heading": "Intro", "body": "Short text."}]
        chunks = chunk_page(sections)
        assert len(chunks) == 1
        assert chunks[0]["heading"] == "Intro"
        assert chunks[0]["text"] == "Short text."

    def test_large_section_is_split(self):
        # Create a section larger than TARGET_CHUNK_SIZE (1500)
        paragraphs = [f"Paragraph {i}. " * 20 for i in range(20)]
        body = "\n\n".join(paragraphs)
        sections = [{"heading": "Big Section", "body": body}]
        chunks = chunk_page(sections)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["heading"] == "Big Section"

    def test_section_boundaries_respected(self):
        sections = [
            {"heading": "A", "body": "Content A."},
            {"heading": "B", "body": "Content B."},
        ]
        chunks = chunk_page(sections)
        assert len(chunks) == 2
        assert chunks[0]["heading"] == "A"
        assert chunks[1]["heading"] == "B"
        assert "Content A" in chunks[0]["text"]
        assert "Content B" in chunks[1]["text"]

    def test_empty_body_skipped(self):
        sections = [
            {"heading": "Empty", "body": ""},
            {"heading": "Full", "body": "Has content."},
        ]
        chunks = chunk_page(sections)
        assert len(chunks) == 1
        assert chunks[0]["heading"] == "Full"


# ---------------------------------------------------------------------------
# compute_content_hash
# ---------------------------------------------------------------------------

class TestContentHash:
    def test_deterministic(self):
        text = "Hello world"
        assert compute_content_hash(text) == compute_content_hash(text)

    def test_different_input_different_hash(self):
        assert compute_content_hash("a") != compute_content_hash("b")


# ---------------------------------------------------------------------------
# extract_page_id_from_url
# ---------------------------------------------------------------------------

class TestExtractPageIdFromUrl:
    def test_pages_pattern(self):
        url = "https://org.atlassian.net/wiki/spaces/ENG/pages/12345/My+Page"
        assert extract_page_id_from_url(url) == "12345"

    def test_page_id_param(self):
        url = "https://org.atlassian.net/wiki/pages/viewpage.action?pageId=67890"
        assert extract_page_id_from_url(url) == "67890"

    def test_no_match(self):
        url = "https://example.com/some/other/path"
        assert extract_page_id_from_url(url) is None

    def test_pages_pattern_no_title(self):
        url = "https://org.atlassian.net/wiki/spaces/SPACE/pages/99999"
        assert extract_page_id_from_url(url) == "99999"


# ---------------------------------------------------------------------------
# build_page_path
# ---------------------------------------------------------------------------

class TestBuildPagePath:
    def test_with_ancestors(self):
        ancestors = [
            {"page_id": "1", "title": "Knowledge Base"},
            {"page_id": "2", "title": "Troubleshooting"},
        ]
        with patch("utils.confluence.fetch_page_ancestors", return_value=ancestors):
            result = build_page_path("3", "Login Issues")
        assert result == "Knowledge Base > Troubleshooting > Login Issues"

    def test_no_ancestors(self):
        with patch("utils.confluence.fetch_page_ancestors", return_value=[]):
            result = build_page_path("1", "Root Page")
        assert result == "Root Page"

    def test_single_ancestor(self):
        ancestors = [{"page_id": "1", "title": "Docs"}]
        with patch("utils.confluence.fetch_page_ancestors", return_value=ancestors):
            result = build_page_path("2", "Setup Guide")
        assert result == "Docs > Setup Guide"

    def test_api_failure_returns_title(self):
        with patch("utils.confluence.fetch_page_ancestors", side_effect=Exception("API error")):
            result = build_page_path("1", "Fallback Title")
        assert result == "Fallback Title"


# ---------------------------------------------------------------------------
# embed_chunk — path parameter
# ---------------------------------------------------------------------------

class TestEmbedChunkPath:
    def test_embed_text_includes_path(self):
        """Verify the embedding input text includes the path when provided."""
        with patch("utils.confluence_pipeline.get_embedding") as mock_emb:
            mock_emb.return_value = [0.0] * 1024
            embed_chunk("chunk content", "Setup", "My Page", "Docs > My Page")
            call_text = mock_emb.call_args[1]["text"]
            assert "Path: Docs > My Page" in call_text
            assert "Page: My Page" in call_text
            assert "Section: Setup" in call_text
            assert "chunk content" in call_text

    def test_embed_text_without_path(self):
        """Without a path, Path: line should not appear."""
        with patch("utils.confluence_pipeline.get_embedding") as mock_emb:
            mock_emb.return_value = [0.0] * 1024
            embed_chunk("chunk content", "Setup", "My Page")
            call_text = mock_emb.call_args[1]["text"]
            assert "Path:" not in call_text
            assert "Page: My Page" in call_text


# ---------------------------------------------------------------------------
# render_ascii_tree
# ---------------------------------------------------------------------------

class TestRenderAsciiTree:
    def test_empty_input(self):
        assert render_ascii_tree([]) == ""

    def test_single_page(self):
        result = render_ascii_tree(["Root"])
        assert result == "Root"

    def test_single_depth_two(self):
        result = render_ascii_tree(["Root > Child"])
        assert "Root" in result
        assert "└── Child" in result

    def test_two_siblings(self):
        paths = [
            "Knowledge Base > FAQ",
            "Knowledge Base > Setup",
        ]
        result = render_ascii_tree(paths)
        lines = result.split("\n")
        assert lines[0] == "Knowledge Base"
        # Both children present (sorted alphabetically)
        assert any("FAQ" in line for line in lines)
        assert any("Setup" in line for line in lines)

    def test_nested_tree(self):
        paths = [
            "KB > Troubleshooting > Login Issues",
            "KB > Troubleshooting > Payment Errors",
            "KB > FAQ",
        ]
        result = render_ascii_tree(paths)
        lines = result.split("\n")
        assert lines[0] == "KB"
        # Verify nesting — Troubleshooting has children
        assert any("Troubleshooting" in line for line in lines)
        assert any("Login Issues" in line for line in lines)
        assert any("Payment Errors" in line for line in lines)
        assert any("FAQ" in line for line in lines)

    def test_multiple_roots(self):
        paths = [
            "Docs > Setup",
            "Wiki > FAQ",
        ]
        result = render_ascii_tree(paths)
        assert "Docs" in result
        assert "Wiki" in result
        assert "Setup" in result
        assert "FAQ" in result

    def test_deep_nesting_uses_correct_connectors(self):
        paths = ["A > B > C > D"]
        result = render_ascii_tree(paths)
        lines = result.split("\n")
        assert lines[0] == "A"
        assert "└── B" in lines[1]
        assert "└── C" in lines[2]
        assert "└── D" in lines[3]

    def test_last_child_uses_corner_connector(self):
        paths = [
            "Root > Alpha",
            "Root > Beta",
        ]
        result = render_ascii_tree(paths)
        lines = result.split("\n")
        # Last child should use └──, earlier ones use ├──
        assert "├── Alpha" in result
        assert "└── Beta" in result
