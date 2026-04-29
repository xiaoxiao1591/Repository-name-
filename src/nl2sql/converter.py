"""NL2SQL converter – translates natural-language questions to SQL.

Uses the OpenAI chat-completions API to generate SQL queries for the
financial reports SQLite database.
"""
from __future__ import annotations

import os
import re
import textwrap
from typing import Optional

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "openai is required. Install with: pip install openai"
    ) from exc

from src.database.schema import SCHEMA_DESCRIPTION

# --------------------------------------------------------------------------- #
# Prompt templates
# --------------------------------------------------------------------------- #

_SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an expert SQL assistant for a financial reports database.
    Given a user question, produce a single valid SQLite SELECT statement
    that answers the question using the provided schema.

    Rules:
    - Output ONLY the SQL statement, nothing else.
    - Do not use backticks or markdown code fences.
    - Use LIKE for partial text matches (case-insensitive).
    - Prefer JOINs over sub-queries where reasonable.
    - Limit results to 20 rows unless the question asks for all.
    - If the question is unanswerable with the schema, output:
      SELECT 'I cannot answer this question with the available data' AS answer;

    Schema:
    {schema}
    """
).strip()

_USER_TEMPLATE = "Question: {question}"

# --------------------------------------------------------------------------- #
# SQL safety guard
# --------------------------------------------------------------------------- #

_DANGEROUS_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH)\b",
    re.IGNORECASE,
)


def _is_safe_sql(sql: str) -> bool:
    """Return True only if the SQL looks like a read-only SELECT."""
    stripped = sql.strip().upper()
    if not stripped.startswith("SELECT"):
        return False
    if _DANGEROUS_PATTERN.search(sql):
        return False
    return True


# --------------------------------------------------------------------------- #
# Converter
# --------------------------------------------------------------------------- #


class NL2SQLConverter:
    """Convert natural-language questions to SQL using an LLM.

    Parameters
    ----------
    api_key:
        OpenAI API key.  Falls back to the ``OPENAI_API_KEY`` env var.
    model:
        OpenAI model to use.  Defaults to ``gpt-4o-mini``.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def convert(self, question: str) -> str:
        """Translate *question* to a SQL SELECT statement.

        Parameters
        ----------
        question:
            A natural-language question about financial data.

        Returns
        -------
        str
            A SQL SELECT statement (validated as read-only).

        Raises
        ------
        ValueError
            If the LLM generates a non-SELECT or potentially dangerous statement.
        """
        system_prompt = _SYSTEM_PROMPT.format(schema=SCHEMA_DESCRIPTION)
        user_message = _USER_TEMPLATE.format(question=question)

        response = self._get_client().chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
            max_tokens=512,
        )

        sql = response.choices[0].message.content or ""
        sql = sql.strip().strip("`")
        # Strip any "sql" language tag that might slip through
        if sql.lower().startswith("sql"):
            sql = sql[3:].strip()

        if not _is_safe_sql(sql):
            raise ValueError(
                f"NL2SQL produced a non-SELECT or unsafe statement: {sql!r}"
            )

        return sql
