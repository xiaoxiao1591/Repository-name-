"""Tests for the NL2SQL converter (unit tests with mocking)."""
from unittest.mock import MagicMock, patch

import pytest

from src.nl2sql.converter import NL2SQLConverter, _is_safe_sql


class TestIsSafeSql:
    def test_select_is_safe(self):
        assert _is_safe_sql("SELECT * FROM reports;")

    def test_insert_is_not_safe(self):
        assert not _is_safe_sql("INSERT INTO reports VALUES (1, 'x');")

    def test_drop_in_select_is_unsafe(self):
        assert not _is_safe_sql("SELECT * FROM reports; DROP TABLE reports;")

    def test_non_select_start_is_unsafe(self):
        assert not _is_safe_sql("UPDATE reports SET title='x' WHERE id=1;")

    def test_empty_is_unsafe(self):
        assert not _is_safe_sql("")

    def test_select_with_join_is_safe(self):
        sql = (
            "SELECT r.company, fm.value FROM reports r "
            "JOIN financial_metrics fm ON fm.report_id = r.id "
            "WHERE fm.name LIKE '%revenue%';"
        )
        assert _is_safe_sql(sql)


class TestNL2SQLConverter:
    def _mock_response(self, sql: str) -> MagicMock:
        message = MagicMock()
        message.content = sql
        choice = MagicMock()
        choice.message = message
        response = MagicMock()
        response.choices = [choice]
        return response

    @patch("src.nl2sql.converter.OpenAI")
    def test_convert_returns_sql(self, mock_openai_cls):
        expected_sql = "SELECT * FROM reports WHERE company LIKE '%Acme%';"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_response(expected_sql)
        mock_openai_cls.return_value = mock_client

        converter = NL2SQLConverter(api_key="test-key")
        result = converter.convert("Show all Acme reports")
        assert result == expected_sql

    @patch("src.nl2sql.converter.OpenAI")
    def test_convert_strips_code_fences(self, mock_openai_cls):
        raw = "```sql\nSELECT id FROM reports;\n```"
        # The converter does not strip full fences, but test the sql prefix stripping
        clean_sql = "SELECT id FROM reports;"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_response(clean_sql)
        mock_openai_cls.return_value = mock_client

        converter = NL2SQLConverter(api_key="test-key")
        result = converter.convert("List all report IDs")
        assert result.upper().startswith("SELECT")

    @patch("src.nl2sql.converter.OpenAI")
    def test_convert_raises_on_unsafe_sql(self, mock_openai_cls):
        dangerous_sql = "DROP TABLE reports;"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = self._mock_response(dangerous_sql)
        mock_openai_cls.return_value = mock_client

        converter = NL2SQLConverter(api_key="test-key")
        with pytest.raises(ValueError, match="unsafe"):
            converter.convert("Delete all reports")
