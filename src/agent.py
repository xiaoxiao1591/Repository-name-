"""AI-driven financial report question-answering agent.

The agent orchestrates:

1. **Parsing** – load PDF or Markdown financial reports.
2. **Ingestion** – populate the SQLite database with structured data.
3. **NL2SQL** – translate natural-language questions to SQL and execute them.
4. **Retrieval** – surface relevant text passages to supplement SQL results.
5. **Answer synthesis** – use an LLM to produce a coherent final answer.
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Optional

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover
    raise ImportError("openai is required. Install with: pip install openai") from exc

from src.database.builder import DatabaseBuilder
from src.models import ParsedReport
from src.nl2sql.converter import NL2SQLConverter
from src.retrieval.retriever import Retriever


def _load_env() -> None:
    """Load .env file if python-dotenv is available."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Parser dispatch
# --------------------------------------------------------------------------- #


def parse_report(path: str | Path) -> ParsedReport:
    """Auto-detect the file type and parse the financial report.

    Parameters
    ----------
    path:
        Path to a ``.pdf`` or ``.md`` file.

    Returns
    -------
    ParsedReport
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from src.parsers.pdf_parser import parse_pdf

        return parse_pdf(path)
    elif suffix in (".md", ".markdown"):
        from src.parsers.markdown_parser import parse_markdown

        return parse_markdown(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix!r}. Use .pdf or .md/.markdown.")


# --------------------------------------------------------------------------- #
# Answer synthesis prompt
# --------------------------------------------------------------------------- #

_SYNTHESIS_SYSTEM = textwrap.dedent(
    """
    You are a financial analyst assistant.  Use the structured query results
    and the relevant text passages below to answer the user's question
    accurately and concisely.  Quote specific numbers where available.
    If the data is insufficient to answer definitively, say so honestly.
    """
).strip()

_SYNTHESIS_USER = textwrap.dedent(
    """
    Question: {question}

    SQL Query Results:
    {sql_results}

    Relevant Passages:
    {passages}
    """
).strip()


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #


class FinancialReportAgent:
    """End-to-end agent for querying financial reports.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.
    api_key:
        OpenAI API key.  Falls back to the ``OPENAI_API_KEY`` env var.
    model:
        OpenAI model for answer synthesis.  Defaults to ``gpt-4o-mini``.
    top_k:
        Number of retrieved text chunks to pass to the synthesiser.
    """

    def __init__(
        self,
        db_path: str | Path = "financial_reports.db",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        top_k: int = 5,
    ) -> None:
        _load_env()
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self._db = DatabaseBuilder(db_path)
        self._nl2sql = NL2SQLConverter(api_key=self._api_key, model=self._model)
        self._retriever: Optional[Retriever] = None
        self._openai_client: Optional[OpenAI] = None
        self._top_k = top_k

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    def open(self) -> "FinancialReportAgent":
        """Open the database connection."""
        self._db.connect()
        self._retriever = Retriever(self._db, top_k=self._top_k)
        return self

    def close(self) -> None:
        """Close the database connection."""
        self._db.close()

    def __enter__(self) -> "FinancialReportAgent":
        return self.open()

    def __exit__(self, *_) -> None:
        self.close()

    # ---------------------------------------------------------------------- #
    # Ingestion
    # ---------------------------------------------------------------------- #

    def ingest(self, path: str | Path) -> int:
        """Parse and ingest a financial report into the database.

        Parameters
        ----------
        path:
            Path to a PDF or Markdown financial report.

        Returns
        -------
        int
            Database ID of the newly-ingested report.
        """
        if not self._db._conn:
            raise RuntimeError("Agent is not open. Call open() or use as context manager.")

        report = parse_report(path)
        report_id = self._db.ingest_report(report)

        # Invalidate retriever cache so new chunks are indexed
        if self._retriever:
            self._retriever.invalidate_cache()

        return report_id

    # ---------------------------------------------------------------------- #
    # Querying
    # ---------------------------------------------------------------------- #

    def query(
        self,
        question: str,
        company: Optional[str] = None,
        use_retrieval: bool = True,
    ) -> dict:
        """Answer a natural-language question about the ingested reports.

        Parameters
        ----------
        question:
            Natural-language question (e.g. "What was Apple's revenue in 2023?").
        company:
            Optional company name to scope both SQL and retrieval.
        use_retrieval:
            Whether to supplement SQL results with retrieved text passages.

        Returns
        -------
        dict
            Keys: ``question``, ``sql``, ``sql_results``, ``passages``, ``answer``.
        """
        if not self._db._conn:
            raise RuntimeError("Agent is not open. Call open() or use as context manager.")

        # 1. NL → SQL → execute
        sql_results: list[dict] = []
        sql_query = ""
        try:
            sql_query = self._nl2sql.convert(question)
            sql_results = self._db.execute_query(sql_query)
        except Exception as exc:
            sql_query = f"[NL2SQL error: {exc}]"

        # 2. Retrieve relevant passages
        passages: list[dict] = []
        if use_retrieval and self._retriever:
            passages = self._retriever.retrieve(question, company=company)

        # 3. Synthesise answer
        answer = self._synthesise(question, sql_results, passages)

        return {
            "question": question,
            "sql": sql_query,
            "sql_results": sql_results,
            "passages": passages,
            "answer": answer,
        }

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=self._api_key)
        return self._openai_client

    def _synthesise(
        self,
        question: str,
        sql_results: list[dict],
        passages: list[dict],
    ) -> str:
        """Produce a final answer by calling the LLM synthesiser."""
        if not self._api_key:
            # Offline fallback: format results directly
            return self._offline_answer(question, sql_results, passages)

        sql_text = (
            "\n".join(str(r) for r in sql_results[:20])
            if sql_results
            else "No SQL results."
        )
        passage_text = (
            "\n---\n".join(
                f"[{p.get('company','')} | {p.get('period','')} | "
                f"section: {p.get('section','')!r}]\n{p.get('text','')}"
                for p in passages
            )
            if passages
            else "No text passages retrieved."
        )

        user_message = _SYNTHESIS_USER.format(
            question=question,
            sql_results=sql_text,
            passages=passage_text,
        )

        try:
            response = self._get_openai_client().chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _SYNTHESIS_SYSTEM},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.2,
                max_tokens=1024,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            return self._offline_answer(question, sql_results, passages, error=str(exc))

    @staticmethod
    def _offline_answer(
        question: str,
        sql_results: list[dict],
        passages: list[dict],
        error: Optional[str] = None,
    ) -> str:
        """Produce a plain-text answer without an LLM (offline mode)."""
        lines = []
        if error:
            lines.append(f"[LLM unavailable: {error}]")
        if sql_results:
            lines.append("SQL Results:")
            for row in sql_results[:10]:
                lines.append(f"  {row}")
        if passages:
            lines.append("Relevant passages:")
            for p in passages[:3]:
                excerpt = p.get("text", "")[:200]
                lines.append(
                    f"  [{p.get('company','')} | {p.get('period','')}] {excerpt}…"
                )
        if not lines:
            lines.append("No data found for your question.")
        return "\n".join(lines)

    # ---------------------------------------------------------------------- #
    # Convenience: list ingested reports
    # ---------------------------------------------------------------------- #

    def list_reports(self) -> list[dict]:
        """Return metadata for all ingested reports."""
        return self._db.list_reports()
