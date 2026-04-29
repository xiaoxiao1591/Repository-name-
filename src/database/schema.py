"""Financial database schema and DDL statements.

The database uses SQLite and contains the following tables:

* **reports** – one row per ingested financial report.
* **financial_metrics** – structured financial figures (revenue, net income, …).
* **report_chunks** – text chunks used for retrieval / keyword search.
"""
from __future__ import annotations

# --------------------------------------------------------------------------- #
# DDL
# --------------------------------------------------------------------------- #

CREATE_REPORTS_TABLE = """
CREATE TABLE IF NOT EXISTS reports (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    company     TEXT    NOT NULL,
    period      TEXT    NOT NULL,
    report_type TEXT    NOT NULL,
    source_path TEXT    NOT NULL,
    ingested_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""

CREATE_FINANCIAL_METRICS_TABLE = """
CREATE TABLE IF NOT EXISTS financial_metrics (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id   INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
    name        TEXT    NOT NULL,
    value       REAL    NOT NULL,
    unit        TEXT    NOT NULL DEFAULT '',
    period      TEXT    NOT NULL DEFAULT '',
    category    TEXT    NOT NULL DEFAULT 'other'
);
"""

CREATE_REPORT_CHUNKS_TABLE = """
CREATE TABLE IF NOT EXISTS report_chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id   INTEGER NOT NULL REFERENCES reports(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page        INTEGER NOT NULL DEFAULT 0,
    section     TEXT    NOT NULL DEFAULT '',
    text        TEXT    NOT NULL
);
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_metrics_report_id ON financial_metrics(report_id);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_name ON financial_metrics(name);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_category ON financial_metrics(category);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_report_id ON report_chunks(report_id);",
    "CREATE INDEX IF NOT EXISTS idx_reports_company ON reports(company);",
]

ALL_DDL = [
    CREATE_REPORTS_TABLE,
    CREATE_FINANCIAL_METRICS_TABLE,
    CREATE_REPORT_CHUNKS_TABLE,
    *CREATE_INDEXES,
]

# --------------------------------------------------------------------------- #
# Human-readable schema description (fed to the NL2SQL prompt)
# --------------------------------------------------------------------------- #

SCHEMA_DESCRIPTION = """
Database schema (SQLite):

Table: reports
  id          INTEGER  PRIMARY KEY
  title       TEXT     Report title (file stem)
  company     TEXT     Company name
  period      TEXT     Reporting period (e.g. "Fiscal Year 2023")
  report_type TEXT     "annual", "quarterly", "interim", or "unknown"
  source_path TEXT     Original file path
  ingested_at TEXT     Timestamp when the report was ingested

Table: financial_metrics
  id          INTEGER  PRIMARY KEY
  report_id   INTEGER  Foreign key → reports.id
  name        TEXT     Metric label (e.g. "Revenue", "Net Income")
  value       REAL     Numeric value (in millions USD unless unit is empty)
  unit        TEXT     Unit label (e.g. "M" for millions, "" for raw)
  period      TEXT     Reporting period for this metric
  category    TEXT     "income_statement", "balance_sheet", "cash_flow", "other"

Table: report_chunks
  id          INTEGER  PRIMARY KEY
  report_id   INTEGER  Foreign key → reports.id
  chunk_index INTEGER  Zero-based chunk order within the report
  page        INTEGER  Source page number (0 for Markdown)
  section     TEXT     Section heading context
  text        TEXT     Raw text content of the chunk

Notes:
- All monetary values in financial_metrics are in millions (M) USD by default.
- Use LIKE '%...' for fuzzy matching on metric names.
- JOIN reports ON financial_metrics.report_id = reports.id to filter by company/period.
"""
