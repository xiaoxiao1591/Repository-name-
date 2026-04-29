"""Tests for database builder and schema."""
import pytest
from src.database.builder import DatabaseBuilder
from src.models import FinancialMetric, ParsedReport, ReportChunk


def _make_report(title="Test Report") -> ParsedReport:
    return ParsedReport(
        title=title,
        company="Test Corp",
        period="Fiscal Year 2023",
        report_type="annual",
        source_path="/tmp/test.pdf",
        raw_text="Test Corp Annual Report 2023",
        metrics=[
            FinancialMetric(
                name="Total Revenue",
                value=1000.0,
                unit="M",
                period="Fiscal Year 2023",
                category="income_statement",
            ),
            FinancialMetric(
                name="Net Income",
                value=150.0,
                unit="M",
                period="Fiscal Year 2023",
                category="income_statement",
            ),
            FinancialMetric(
                name="Total Assets",
                value=5000.0,
                unit="M",
                period="Fiscal Year 2023",
                category="balance_sheet",
            ),
        ],
        chunks=[
            ReportChunk(
                text="Test Corp had revenues of $1B in fiscal year 2023.",
                source="/tmp/test.pdf",
                page=1,
                section="Overview",
                chunk_index=0,
            ),
            ReportChunk(
                text="Net income rose 10% year-over-year.",
                source="/tmp/test.pdf",
                page=2,
                section="Income Statement",
                chunk_index=1,
            ),
        ],
        tables=[{"Metric": "Total Revenue", "Value": "1000M"}],
    )


@pytest.fixture()
def db(tmp_path):
    """Open an in-memory-ish temporary database."""
    builder = DatabaseBuilder(tmp_path / "test.db")
    builder.connect()
    yield builder
    builder.close()


class TestDatabaseSchema:
    def test_tables_created(self, db):
        rows = db.execute_query(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        table_names = {r["name"] for r in rows}
        assert "reports" in table_names
        assert "financial_metrics" in table_names
        assert "report_chunks" in table_names


class TestIngestReport:
    def test_ingest_returns_id(self, db):
        report = _make_report()
        report_id = db.ingest_report(report)
        assert isinstance(report_id, int)
        assert report_id >= 1

    def test_ingest_stores_report_metadata(self, db):
        report = _make_report("My Annual Report")
        db.ingest_report(report)
        reports = db.list_reports()
        assert len(reports) == 1
        r = reports[0]
        assert r["title"] == "My Annual Report"
        assert r["company"] == "Test Corp"
        assert r["period"] == "Fiscal Year 2023"
        assert r["report_type"] == "annual"

    def test_ingest_stores_metrics(self, db):
        report = _make_report()
        report_id = db.ingest_report(report)
        metrics = db.get_report_metrics(report_id)
        assert len(metrics) == 3
        names = {m["name"] for m in metrics}
        assert "Total Revenue" in names
        assert "Net Income" in names

    def test_ingest_stores_chunks(self, db):
        report = _make_report()
        report_id = db.ingest_report(report)
        chunks = db.execute_query(
            "SELECT * FROM report_chunks WHERE report_id = ?", (report_id,)
        )
        assert len(chunks) == 2
        sections = {c["section"] for c in chunks}
        assert "Overview" in sections

    def test_multiple_reports(self, db):
        db.ingest_report(_make_report("Report A"))
        db.ingest_report(_make_report("Report B"))
        reports = db.list_reports()
        assert len(reports) == 2


class TestSearchChunks:
    def test_keyword_match(self, db):
        db.ingest_report(_make_report())
        results = db.search_chunks("revenues")
        assert len(results) >= 1
        assert any("revenues" in r["text"].lower() for r in results)

    def test_no_match_returns_empty(self, db):
        db.ingest_report(_make_report())
        results = db.search_chunks("XYZNOTEXISTINGTERM12345")
        assert results == []


class TestExecuteQuery:
    def test_select_reports(self, db):
        db.ingest_report(_make_report())
        rows = db.execute_query("SELECT company, period FROM reports;")
        assert len(rows) == 1
        assert rows[0]["company"] == "Test Corp"

    def test_aggregate_metrics(self, db):
        db.ingest_report(_make_report())
        rows = db.execute_query(
            "SELECT SUM(value) as total FROM financial_metrics WHERE category='income_statement';"
        )
        assert rows[0]["total"] == pytest.approx(1150.0)


class TestConnectionGuard:
    def test_raises_if_not_connected(self, tmp_path):
        builder = DatabaseBuilder(tmp_path / "guard.db")
        with pytest.raises(RuntimeError, match="not open"):
            builder.execute_query("SELECT 1;")

    def test_raises_ingest_if_not_connected(self, tmp_path):
        builder = DatabaseBuilder(tmp_path / "guard2.db")
        with pytest.raises(RuntimeError, match="not open"):
            builder.ingest_report(_make_report())
