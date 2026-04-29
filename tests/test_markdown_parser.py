"""Tests for the Markdown parser."""
import textwrap
from pathlib import Path

import pytest

from src.parsers.markdown_parser import parse_markdown


@pytest.fixture()
def sample_md(tmp_path: Path) -> Path:
    """Write a minimal Markdown financial report to a temp file."""
    content = textwrap.dedent(
        """\
        # Acme Corp Annual Report

        Annual Report for Fiscal Year 2023

        ## Income Statement

        | Metric           | FY2023  |
        |------------------|---------|
        | Total Revenue    | $500M   |
        | Net Income       | $80M    |
        | Gross Profit     | $200M   |

        ## Balance Sheet

        | Metric           | FY2023  |
        |------------------|---------|
        | Total Assets     | $1.2B   |
        | Total Liabilities| $600M   |

        ## Overview

        Acme Corp had a strong fiscal year 2023 with revenue growth of 12%.
        The company expanded operations into new markets.
        """
    )
    p = tmp_path / "acme_annual_2023.md"
    p.write_text(content, encoding="utf-8")
    return p


def test_parse_markdown_returns_parsed_report(sample_md):
    report = parse_markdown(sample_md)
    assert report.title == "acme_annual_2023"
    assert "Acme" in report.company
    assert report.source_path == str(sample_md)


def test_parse_markdown_detects_period(sample_md):
    report = parse_markdown(sample_md)
    assert "2023" in report.period


def test_parse_markdown_detects_report_type(sample_md):
    report = parse_markdown(sample_md)
    assert report.report_type == "annual"


def test_parse_markdown_extracts_metrics(sample_md):
    report = parse_markdown(sample_md)
    assert len(report.metrics) > 0
    names = [m.name.lower() for m in report.metrics]
    assert any("revenue" in n for n in names)


def test_parse_markdown_classifies_metrics(sample_md):
    report = parse_markdown(sample_md)
    cats = {m.category for m in report.metrics}
    assert "income_statement" in cats or "balance_sheet" in cats


def test_parse_markdown_creates_chunks(sample_md):
    report = parse_markdown(sample_md)
    assert len(report.chunks) > 0
    for chunk in report.chunks:
        assert chunk.text.strip()
        assert chunk.source == str(sample_md)


def test_parse_markdown_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_markdown(tmp_path / "nonexistent.md")


def test_parse_markdown_tables_extracted(sample_md):
    report = parse_markdown(sample_md)
    assert len(report.tables) > 0
