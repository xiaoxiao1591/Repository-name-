"""PDF parser for financial reports.

Uses *pdfplumber* to extract both textual content and tabular data from PDF
files.  Tables are heuristically matched against known financial-statement
structures to produce :class:`~src.models.FinancialMetric` instances.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

try:
    import pdfplumber
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pdfplumber is required for PDF parsing. Install it with: pip install pdfplumber"
    ) from exc

from src.models import (
    FinancialMetric,
    ParsedReport,
    ReportChunk,
    classify_metric,
    extract_value_from_text,
)

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_PERIOD_RE = re.compile(
    r"(?:fiscal\s+year|fy|year\s+ended?|quarter\s+ended?|q[1-4])"
    r"[\s\S]{0,40}?(\d{4})",
    re.IGNORECASE,
)
_COMPANY_HINTS = re.compile(
    r"^(.*?)\s+(?:annual|quarterly|10-k|10-q|financial\s+report)",
    re.IGNORECASE | re.MULTILINE,
)
_CHUNK_SIZE = 400  # characters per retrieval chunk
_CHUNK_OVERLAP = 80


def _split_text_into_chunks(
    text: str,
    source: str,
    page: int,
    section: str,
    start_index: int,
) -> list[ReportChunk]:
    """Split *text* into overlapping chunks for retrieval."""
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
                    page=page,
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


def _detect_company(text: str) -> str:
    m = _COMPANY_HINTS.search(text[:1000])
    if m:
        return m.group(1).strip()
    # Fall back: first non-empty line
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return "Unknown Company"


def _parse_table_rows(table: list[list[Optional[str]]]) -> list[dict]:
    """Convert a raw pdfplumber table (list-of-lists) to list-of-dicts."""
    if not table:
        return []
    # First row is the header
    header = [str(h).strip() if h else f"col{i}" for i, h in enumerate(table[0])]
    rows = []
    for raw_row in table[1:]:
        if raw_row is None:
            continue
        row = {header[i]: (str(cell).strip() if cell else "") for i, cell in enumerate(raw_row) if i < len(header)}
        rows.append(row)
    return rows


def _metrics_from_table_rows(
    rows: list[dict], period: str
) -> list[FinancialMetric]:
    """Heuristically extract FinancialMetric objects from table rows."""
    metrics: list[FinancialMetric] = []
    for row in rows:
        # Expect first column to be label, subsequent columns to be values
        items = list(row.values())
        if len(items) < 2:
            continue
        label = items[0]
        for val_raw in items[1:]:
            result = extract_value_from_text(str(val_raw))
            if result is None:
                continue
            val, unit = result
            category = classify_metric(label)
            metrics.append(
                FinancialMetric(
                    name=label,
                    value=val,
                    unit=unit,
                    period=period,
                    category=category,
                )
            )
            break  # only first parseable value column
    return metrics


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def parse_pdf(path: str | Path) -> ParsedReport:
    """Parse a PDF financial report and return a :class:`ParsedReport`.

    Parameters
    ----------
    path:
        Filesystem path to the PDF file.

    Returns
    -------
    ParsedReport
        Structured representation of the financial report.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    all_text_parts: list[str] = []
    all_chunks: list[ReportChunk] = []
    all_metrics: list[FinancialMetric] = []
    all_tables: list[dict] = []
    chunk_counter = 0

    with pdfplumber.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            all_text_parts.append(page_text)

            # Chunk text for retrieval
            new_chunks = _split_text_into_chunks(
                page_text, str(path), page_num, "", chunk_counter
            )
            chunk_counter += len(new_chunks)
            all_chunks.extend(new_chunks)

            # Extract tables
            for table in page.extract_tables() or []:
                rows = _parse_table_rows(table)
                all_tables.extend(rows)

    full_text = "\n".join(all_text_parts)
    period = _detect_period(full_text)
    company = _detect_company(full_text)

    # Extract metrics from tables after we know the period
    for row_dict in all_tables:
        items = list(row_dict.values())
        if not items:
            continue
        label = items[0]
        for val_raw in items[1:]:
            result = extract_value_from_text(str(val_raw))
            if result is None:
                continue
            val, unit = result
            all_metrics.append(
                FinancialMetric(
                    name=label,
                    value=val,
                    unit=unit,
                    period=period,
                    category=classify_metric(label),
                )
            )
            break

    return ParsedReport(
        title=path.stem,
        company=company,
        period=period,
        report_type=_infer_report_type(full_text),
        source_path=str(path),
        raw_text=full_text,
        metrics=all_metrics,
        chunks=all_chunks,
        tables=all_tables,
    )


def _infer_report_type(text: str) -> str:
    lower = text[:3000].lower()
    if "10-k" in lower or "annual report" in lower:
        return "annual"
    if "10-q" in lower or "quarterly report" in lower:
        return "quarterly"
    if "interim" in lower:
        return "interim"
    return "unknown"
