"""Database builder – creates and populates the SQLite financial database."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from src.database.schema import ALL_DDL
from src.models import ParsedReport


class DatabaseBuilder:
    """Create and manage the SQLite financial reports database.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Defaults to
        ``financial_reports.db`` in the current directory.
    """

    def __init__(self, db_path: str | Path = "financial_reports.db") -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    # ---------------------------------------------------------------------- #
    # Connection management
    # ---------------------------------------------------------------------- #

    def connect(self) -> "DatabaseBuilder":
        """Open (or create) the SQLite database and apply the schema."""
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.row_factory = sqlite3.Row
        self._apply_schema()
        return self

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "DatabaseBuilder":
        return self.connect()

    def __exit__(self, *_) -> None:
        self.close()

    # ---------------------------------------------------------------------- #
    # Schema
    # ---------------------------------------------------------------------- #

    def _apply_schema(self) -> None:
        assert self._conn is not None
        with self._conn:
            for ddl in ALL_DDL:
                self._conn.execute(ddl)

    # ---------------------------------------------------------------------- #
    # Ingestion
    # ---------------------------------------------------------------------- #

    def ingest_report(self, report: ParsedReport) -> int:
        """Insert a parsed report into the database.

        Returns the primary key of the newly-inserted *reports* row.

        Raises
        ------
        RuntimeError
            If the database connection has not been opened.
        """
        if self._conn is None:
            raise RuntimeError("Database connection is not open. Call connect() first.")

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO reports (title, company, period, report_type, source_path)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    report.title,
                    report.company,
                    report.period,
                    report.report_type,
                    report.source_path,
                ),
            )
            report_id = cursor.lastrowid

            # Insert metrics
            if report.metrics:
                self._conn.executemany(
                    """
                    INSERT INTO financial_metrics (report_id, name, value, unit, period, category)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            report_id,
                            m.name,
                            m.value,
                            m.unit,
                            m.period,
                            m.category,
                        )
                        for m in report.metrics
                    ],
                )

            # Insert chunks
            if report.chunks:
                self._conn.executemany(
                    """
                    INSERT INTO report_chunks (report_id, chunk_index, page, section, text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            report_id,
                            c.chunk_index,
                            c.page,
                            c.section,
                            c.text,
                        )
                        for c in report.chunks
                    ],
                )

        return report_id

    # ---------------------------------------------------------------------- #
    # Query helpers
    # ---------------------------------------------------------------------- #

    def execute_query(self, sql: str, params: tuple = ()) -> list[dict]:
        """Execute a read-only SQL query and return rows as a list of dicts.

        Parameters
        ----------
        sql:
            SQL SELECT statement.
        params:
            Optional parameter tuple for parameterised queries.

        Returns
        -------
        list[dict]
            Each row represented as a dictionary.
        """
        if self._conn is None:
            raise RuntimeError("Database connection is not open. Call connect() first.")
        cursor = self._conn.execute(sql, params)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def list_reports(self) -> list[dict]:
        """Return all ingested reports (metadata only)."""
        return self.execute_query("SELECT * FROM reports ORDER BY ingested_at DESC;")

    def get_report_metrics(self, report_id: int) -> list[dict]:
        """Return all metrics for a given report ID."""
        return self.execute_query(
            "SELECT * FROM financial_metrics WHERE report_id = ?;",
            (report_id,),
        )

    def search_chunks(self, keyword: str, limit: int = 10) -> list[dict]:
        """Full-text keyword search over report chunks.

        Parameters
        ----------
        keyword:
            Search term (case-insensitive substring match).
        limit:
            Maximum number of chunks to return.
        """
        return self.execute_query(
            """
            SELECT rc.*, r.company, r.period, r.title
            FROM report_chunks rc
            JOIN reports r ON rc.report_id = r.id
            WHERE rc.text LIKE ?
            ORDER BY rc.report_id, rc.chunk_index
            LIMIT ?
            """,
            (f"%{keyword}%", limit),
        )
