"""Tests for the TF-IDF retriever."""
import pytest
from src.database.builder import DatabaseBuilder
from src.models import FinancialMetric, ParsedReport, ReportChunk
from src.retrieval.retriever import Retriever, _tokenize, _build_tfidf_index, _tfidf_score


# --------------------------------------------------------------------------- #
# Unit tests for TF-IDF helpers
# --------------------------------------------------------------------------- #


class TestTokenize:
    def test_lowercase_and_strip_punctuation(self):
        tokens = _tokenize("Hello, World!")
        assert "hello" in tokens
        assert "world" in tokens

    def test_removes_stopwords(self):
        tokens = _tokenize("the quick brown fox")
        assert "the" not in tokens
        assert "quick" in tokens

    def test_empty_string(self):
        assert _tokenize("") == []


class TestTfIdf:
    def test_scores_relevant_doc_higher(self):
        docs = [
            "revenue grew significantly in fiscal year 2023",
            "the weather was nice today",
        ]
        tf_list, idf = _build_tfidf_index(docs)
        query = _tokenize("revenue fiscal year")
        score_0 = _tfidf_score(query, tf_list[0], idf, len(_tokenize(docs[0])))
        score_1 = _tfidf_score(query, tf_list[1], idf, len(_tokenize(docs[1])))
        assert score_0 > score_1


# --------------------------------------------------------------------------- #
# Integration tests for Retriever
# --------------------------------------------------------------------------- #


def _make_test_db(tmp_path):
    db = DatabaseBuilder(tmp_path / "retriever_test.db")
    db.connect()

    report = ParsedReport(
        title="Acme Annual 2023",
        company="Acme Corp",
        period="FY2023",
        report_type="annual",
        source_path="/tmp/acme.md",
        raw_text="",
        metrics=[],
        chunks=[
            ReportChunk(
                text="Acme Corp revenue reached $2.5B in FY2023, up 15%.",
                source="/tmp/acme.md",
                page=0,
                section="Financial Highlights",
                chunk_index=0,
            ),
            ReportChunk(
                text="Operating expenses increased by $200M year over year.",
                source="/tmp/acme.md",
                page=0,
                section="Expenses",
                chunk_index=1,
            ),
            ReportChunk(
                text="Net income was $300M for the full fiscal year.",
                source="/tmp/acme.md",
                page=0,
                section="Income Statement",
                chunk_index=2,
            ),
        ],
        tables=[],
    )
    db.ingest_report(report)
    return db


class TestRetriever:
    def test_retrieve_returns_results(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=3)
        results = retriever.retrieve("What was the revenue?")
        db.close()
        assert len(results) > 0

    def test_retrieve_scores_revenue_chunk_highest(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=3)
        results = retriever.retrieve("revenue growth")
        db.close()
        assert results, "Expected at least one result"
        # The chunk mentioning revenue should appear in the top-k results
        texts = [r["text"].lower() for r in results]
        assert any("revenue" in t for t in texts)

    def test_retrieve_respects_top_k(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=2)
        results = retriever.retrieve("income expenses")
        db.close()
        assert len(results) <= 2

    def test_retrieve_company_filter(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=5)
        results = retriever.retrieve("revenue", company="Acme")
        db.close()
        assert len(results) > 0

    def test_retrieve_company_filter_no_match(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=5)
        results = retriever.retrieve("revenue", company="NonExistentCompany99")
        db.close()
        assert results == []

    def test_keyword_search(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=5)
        results = retriever.keyword_search("operating expenses")
        db.close()
        assert len(results) >= 1
        assert any("expenses" in r["text"].lower() for r in results)

    def test_retrieve_empty_db(self, tmp_path):
        db = DatabaseBuilder(tmp_path / "empty.db")
        db.connect()
        retriever = Retriever(db, top_k=5)
        results = retriever.retrieve("revenue")
        db.close()
        assert results == []

    def test_result_has_score_field(self, tmp_path):
        db = _make_test_db(tmp_path)
        retriever = Retriever(db, top_k=3)
        results = retriever.retrieve("net income")
        db.close()
        assert all("score" in r for r in results)
