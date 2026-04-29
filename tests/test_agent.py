"""Integration tests for the FinancialReportAgent (offline, no API calls)."""
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.agent import FinancialReportAgent, parse_report
from src.models import ParsedReport


# --------------------------------------------------------------------------- #
# parse_report dispatch
# --------------------------------------------------------------------------- #


class TestParseReportDispatch:
    def test_unsupported_extension_raises(self, tmp_path):
        p = tmp_path / "report.docx"
        p.write_text("fake")
        with pytest.raises(ValueError, match="Unsupported"):
            parse_report(p)

    def test_markdown_dispatched(self, tmp_path):
        content = textwrap.dedent(
            """\
            # Corp Q1 2024

            Quarterly Report Q1 2024

            Some financial data here.
            """
        )
        p = tmp_path / "corp_q1.md"
        p.write_text(content, encoding="utf-8")
        report = parse_report(p)
        assert isinstance(report, ParsedReport)
        assert report.title == "corp_q1"


# --------------------------------------------------------------------------- #
# Agent offline (no API key → _offline_answer path)
# --------------------------------------------------------------------------- #


@pytest.fixture()
def sample_md(tmp_path: Path) -> Path:
    content = textwrap.dedent(
        """\
        # Beta Inc Annual Report

        Annual Report Fiscal Year 2022

        ## Income Statement

        | Metric        | FY2022  |
        |---------------|---------|
        | Total Revenue | $800M   |
        | Net Income    | $90M    |

        ## Notes

        Beta Inc delivered solid results in fiscal year 2022 with revenue of $800M.
        The company expanded its product portfolio substantially.
        """
    )
    p = tmp_path / "beta_annual_2022.md"
    p.write_text(content, encoding="utf-8")
    return p


class TestAgentOffline:
    """Tests that run without an OpenAI API key (use offline fallback)."""

    def test_ingest_and_list(self, sample_md, tmp_path):
        with FinancialReportAgent(db_path=tmp_path / "test.db", api_key="") as agent:
            report_id = agent.ingest(sample_md)
            assert report_id >= 1
            reports = agent.list_reports()
            assert len(reports) == 1
            assert "Beta" in reports[0]["company"]

    def test_query_offline_returns_dict(self, sample_md, tmp_path):
        with FinancialReportAgent(db_path=tmp_path / "test2.db", api_key="") as agent:
            agent.ingest(sample_md)
            # Patch NL2SQL to return a safe SQL without calling OpenAI
            with patch.object(
                agent._nl2sql,
                "convert",
                return_value=(
                    "SELECT name, value FROM financial_metrics "
                    "WHERE name LIKE '%Revenue%';"
                ),
            ):
                result = agent.query("What was total revenue?")

        assert "question" in result
        assert "sql" in result
        assert "sql_results" in result
        assert "passages" in result
        assert "answer" in result

    def test_query_sql_results_populated(self, sample_md, tmp_path):
        with FinancialReportAgent(db_path=tmp_path / "test3.db", api_key="") as agent:
            agent.ingest(sample_md)
            with patch.object(
                agent._nl2sql,
                "convert",
                return_value=(
                    "SELECT name, value FROM financial_metrics "
                    "WHERE name LIKE '%Revenue%';"
                ),
            ):
                result = agent.query("Total revenue?")

        assert len(result["sql_results"]) >= 1
        row = result["sql_results"][0]
        assert "value" in row

    def test_query_passages_populated(self, sample_md, tmp_path):
        with FinancialReportAgent(db_path=tmp_path / "test4.db", api_key="") as agent:
            agent.ingest(sample_md)
            with patch.object(
                agent._nl2sql,
                "convert",
                return_value="SELECT * FROM reports LIMIT 1;",
            ):
                result = agent.query("Tell me about Beta Inc revenue")

        assert len(result["passages"]) > 0

    def test_query_without_open_raises(self, tmp_path):
        agent = FinancialReportAgent(db_path=tmp_path / "closed.db", api_key="")
        with pytest.raises(RuntimeError, match="not open"):
            agent.query("something")

    def test_ingest_without_open_raises(self, sample_md, tmp_path):
        agent = FinancialReportAgent(db_path=tmp_path / "closed2.db", api_key="")
        with pytest.raises(RuntimeError, match="not open"):
            agent.ingest(sample_md)
