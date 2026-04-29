"""Markdown parser for financial reports.

Converts Markdown documents (e.g. GitHub-flavoured reports) into structured
:class:`~src.models.ParsedReport` objects, extracting tables and text chunks.
"""
from __future__ import annotations

import re
from pathlib import Path

try:
    import markdown
    from bs4 import BeautifulSoup, Tag
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "markdown and beautifulsoup4 are required. Install with: pip install markdown beautifulsoup4"
    ) from exc

from src.models import (
    FinancialMetric,
    ParsedReport,
    ReportChunk,
    classify_metric,
    extract_value_from_text,
)

_CHUNK_SIZE = 400
_CHUNK_OVERLAP = 80

_PERIOD_RE = re.compile(
    r"(?:fiscal\s+year|fy|year\s+ended?|quarter\s+ended?|q[1-4])"
    r"[\s\S]{0,40}?(\d{4})",
    re.IGNORECASE,
)

_REPORT_TYPE_RE = re.compile(
    r"\b(annual\s+report|10-k|quarterly\s+report|10-q|interim\s+report)\b",
    re.IGNORECASE,
)


def _html_table_to_rows(table: Tag) -> list[dict]:
    """Convert a BeautifulSoup <table> tag into a list-of-dicts."""
    rows: list[dict] = []
    header: list[str] = []

    # Extract header
    thead = table.find("thead")
    if thead:
        ths = [th.get_text(strip=True) for th in thead.find_all(["th", "td"])]
        if ths:
            header = ths

    tbody = table.find("tbody") or table
    for i, tr in enumerate(tbody.find_all("tr")):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if not cells:
            continue
        if not header:
            header = cells
            continue
        row = {header[j]: cells[j] if j < len(cells) else "" for j in range(len(header))}
        rows.append(row)

    return rows


def _split_text_into_chunks(
    text: str,
    source: str,
    section: str,
    start_index: int,
) -> list[ReportChunk]:
    chunks: list[ReportChunk] = []
    pos = 0
    idx = start_index
    while pos < len(text):
        end = pos + _CHUNK_SIZE
        chunk_text = text[pos:end].strip()
        if chunk_text:
            chunks.append(
                ReportChunk(
                    text=chunk_text,
                    source=source,
                    page=0,
                    section=section,
                    chunk_index=idx,
                )
            )
            idx += 1
        pos += _CHUNK_SIZE - _CHUNK_OVERLAP
    return chunks


def _detect_period(text: str) -> str:
    m = _PERIOD_RE.search(text[:2000])
    return m.group(0).strip() if m else ""


def _detect_report_type(text: str) -> str:
    m = _REPORT_TYPE_RE.search(text[:3000])
    if m:
        val = m.group(1).lower()
        if "annual" in val or "10-k" in val:
            return "annual"
        if "quarter" in val or "10-q" in val:
            return "quarterly"
        if "interim" in val:
            return "interim"
    return "unknown"


def parse_markdown(path: str | Path) -> ParsedReport:
    """Parse a Markdown financial report and return a :class:`ParsedReport`.

    Parameters
    ----------
    path:
        Filesystem path to the Markdown file (.md).

    Returns
    -------
    ParsedReport
        Structured representation of the financial report.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    raw_md = path.read_text(encoding="utf-8")

    # Convert to HTML for structured parsing
    md = markdown.Markdown(extensions=["tables", "toc"])
    html = md.convert(raw_md)
    soup = BeautifulSoup(html, "html.parser")

    # Extract plain text (preserve newlines between elements)
    full_text = soup.get_text(separator="\n")

    period = _detect_period(full_text)
    report_type = _detect_report_type(full_text)

    # Extract company name from first H1 or H2
    company = "Unknown Company"
    for tag in ["h1", "h2"]:
        heading = soup.find(tag)
        if heading:
            company = heading.get_text(strip=True)
            break

    # Walk sections (headings act as section labels)
    chunks: list[ReportChunk] = []
    tables: list[dict] = []
    metrics: list[FinancialMetric] = []
    chunk_counter = 0

    current_section = ""
    for element in soup.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
        tag_name = element.name

        if tag_name in ("h1", "h2", "h3"):
            current_section = element.get_text(strip=True)
            continue

        if tag_name == "table":
            rows = _html_table_to_rows(element)
            tables.extend(rows)
            # Extract metrics from table rows
            for row in rows:
                items = list(row.values())
                if len(items) < 2:
                    continue
                label = items[0]
                for val_raw in items[1:]:
                    result = extract_value_from_text(str(val_raw))
                    if result is None:
                        continue
                    val, unit = result
                    metrics.append(
                        FinancialMetric(
                            name=label,
                            value=val,
                            unit=unit,
                            period=period,
                            category=classify_metric(label),
                        )
                    )
                    break
            continue

        # Text element
        text_content = element.get_text(separator=" ", strip=True)
        if not text_content:
            continue
        new_chunks = _split_text_into_chunks(
            text_content,
            str(path),
            current_section,
            chunk_counter,
        )
        chunk_counter += len(new_chunks)
        chunks.extend(new_chunks)

    return ParsedReport(
        title=path.stem,
        company=company,
        period=period,
        report_type=report_type,
        source_path=str(path),
        raw_text=full_text,
        metrics=metrics,
        chunks=chunks,
        tables=tables,
    )
