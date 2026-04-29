"""Shared data models used across all modules."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FinancialMetric:
    """A single financial metric extracted from a report."""

    name: str
    value: float
    unit: str = ""
    period: str = ""
    category: str = ""  # e.g. "income_statement", "balance_sheet", "cash_flow"

    @staticmethod
    def parse_value(raw: str) -> Optional[float]:
        """Convert a string like '$1,234.5M' to a float (in millions)."""
        if not raw:
            return None
        raw = raw.strip().replace(",", "")
        multiplier = 1.0
        if raw.upper().endswith("B"):
            multiplier = 1_000.0
            raw = raw[:-1]
        elif raw.upper().endswith("M"):
            raw = raw[:-1]
        elif raw.upper().endswith("K"):
            multiplier = 0.001
            raw = raw[:-1]
        raw = raw.lstrip("$€£¥")
        try:
            return float(raw) * multiplier
        except ValueError:
            return None


@dataclass
class ReportChunk:
    """A text chunk from a report used for retrieval."""

    text: str
    source: str  # file path or report title
    page: int = 0
    section: str = ""
    chunk_index: int = 0


@dataclass
class ParsedReport:
    """Container for all data extracted from a single financial report."""

    title: str
    company: str
    period: str
    report_type: str  # "annual", "quarterly", "interim"
    source_path: str
    raw_text: str = ""
    metrics: list[FinancialMetric] = field(default_factory=list)
    chunks: list[ReportChunk] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)  # raw table rows as dicts


INCOME_KEYWORDS = frozenset(
    [
        "revenue", "net revenue", "total revenue", "sales", "net sales",
        "gross profit", "operating income", "operating profit",
        "ebit", "ebitda", "net income", "net profit", "net loss",
        "earnings per share", "eps", "diluted eps",
        "cost of goods sold", "cogs", "cost of revenue",
        "operating expenses", "interest expense", "income tax",
    ]
)

BALANCE_SHEET_KEYWORDS = frozenset(
    [
        "total assets", "total liabilities", "shareholders equity",
        "stockholders equity", "total equity", "current assets",
        "current liabilities", "long-term debt", "short-term debt",
        "cash and equivalents", "cash and cash equivalents",
        "accounts receivable", "inventory", "goodwill", "intangible assets",
        "property plant and equipment", "retained earnings",
    ]
)

CASH_FLOW_KEYWORDS = frozenset(
    [
        "operating cash flow", "cash from operations",
        "investing activities", "financing activities",
        "capital expenditures", "capex", "free cash flow",
        "dividends paid", "share repurchases", "buybacks",
    ]
)


def classify_metric(name: str) -> str:
    """Return the statement category for a metric name."""
    lower = name.lower()
    if any(kw in lower for kw in INCOME_KEYWORDS):
        return "income_statement"
    if any(kw in lower for kw in BALANCE_SHEET_KEYWORDS):
        return "balance_sheet"
    if any(kw in lower for kw in CASH_FLOW_KEYWORDS):
        return "cash_flow"
    return "other"


# Regex patterns for extracting financial values from text
_VALUE_PATTERN = re.compile(
    r"\$?\s*(?P<value>[\d,]+(?:\.\d+)?)\s*(?P<unit>[BMK](?:illion|n)?)?",
    re.IGNORECASE,
)


def extract_value_from_text(text: str) -> Optional[tuple[float, str]]:
    """Return (numeric_value_in_millions, unit_label) or None."""
    m = _VALUE_PATTERN.search(text)
    if not m:
        return None
    raw = m.group("value").replace(",", "")
    unit_raw = (m.group("unit") or "").upper()
    try:
        val = float(raw)
    except ValueError:
        return None
    if unit_raw.startswith("B"):
        val *= 1_000.0
        unit = "M"
    elif unit_raw.startswith("M"):
        unit = "M"
    elif unit_raw.startswith("K"):
        val /= 1_000.0
        unit = "M"
    else:
        unit = ""
    return val, unit
