"""Report retriever – finds relevant text chunks for a query.

Implements two complementary retrieval strategies:

1. **Keyword retrieval** – simple substring search against the SQLite
   ``report_chunks`` table; fast, no external dependencies.
2. **TF-IDF retrieval** – builds an in-memory TF-IDF index from all
   stored chunks and scores them against the query; works without an
   embedding model or internet connection.

The :class:`Retriever` class composes both strategies and returns a merged,
de-duplicated ranked list.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Optional

from src.database.builder import DatabaseBuilder


# --------------------------------------------------------------------------- #
# TF-IDF helpers (pure Python, no external deps)
# --------------------------------------------------------------------------- #

_PUNCT_RE = re.compile(rf"[{re.escape(string.punctuation)}]")
_STOPWORDS = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "to", "was", "were", "will", "with",
    ]
)


def _tokenize(text: str) -> list[str]:
    text = _PUNCT_RE.sub(" ", text.lower())
    return [t for t in text.split() if t and t not in _STOPWORDS and len(t) > 1]


def _build_tfidf_index(
    documents: list[str],
) -> tuple[list[Counter], dict[str, float]]:
    """Return (term-frequency counters, IDF mapping)."""
    tf_list: list[Counter] = []
    df: Counter[str] = Counter()

    for doc in documents:
        tokens = _tokenize(doc)
        tf = Counter(tokens)
        tf_list.append(tf)
        for term in set(tokens):
            df[term] += 1

    n = len(documents)
    idf: dict[str, float] = {
        term: math.log((n + 1) / (count + 1)) + 1.0
        for term, count in df.items()
    }
    return tf_list, idf


def _tfidf_score(
    query_tokens: list[str],
    tf: Counter,
    idf: dict[str, float],
    doc_len: int,
) -> float:
    score = 0.0
    for term in query_tokens:
        if term in tf and term in idf:
            score += (tf[term] / max(doc_len, 1)) * idf[term]
    return score


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #


class Retriever:
    """Retrieve relevant report chunks for a natural-language query.

    Parameters
    ----------
    db:
        An open :class:`~src.database.builder.DatabaseBuilder` instance.
    top_k:
        Number of top chunks to return.
    """

    def __init__(self, db: DatabaseBuilder, top_k: int = 5) -> None:
        self._db = db
        self.top_k = top_k
        self._chunk_cache: Optional[list[dict]] = None
        self._tf_list: Optional[list[Counter]] = None
        self._idf: Optional[dict[str, float]] = None

    # ---------------------------------------------------------------------- #
    # Index management
    # ---------------------------------------------------------------------- #

    def _load_chunks(self) -> list[dict]:
        if self._chunk_cache is None:
            self._chunk_cache = self._db.execute_query(
                """
                SELECT rc.id, rc.text, rc.section, rc.page, rc.chunk_index,
                       r.company, r.period, r.title, r.report_type
                FROM report_chunks rc
                JOIN reports r ON rc.report_id = r.id
                ORDER BY rc.report_id, rc.chunk_index
                """
            )
        return self._chunk_cache

    def _build_index(self) -> None:
        chunks = self._load_chunks()
        texts = [c["text"] for c in chunks]
        self._tf_list, self._idf = _build_tfidf_index(texts)

    def invalidate_cache(self) -> None:
        """Force re-loading chunks from the database on next retrieval."""
        self._chunk_cache = None
        self._tf_list = None
        self._idf = None

    # ---------------------------------------------------------------------- #
    # Retrieval
    # ---------------------------------------------------------------------- #

    def retrieve(self, query: str, company: Optional[str] = None) -> list[dict]:
        """Return the *top_k* most relevant chunks for *query*.

        Parameters
        ----------
        query:
            Natural-language query string.
        company:
            Optional company name filter (case-insensitive substring).

        Returns
        -------
        list[dict]
            Each dict has keys: ``text``, ``section``, ``page``,
            ``company``, ``period``, ``title``, ``score``.
        """
        chunks = self._load_chunks()
        if not chunks:
            return []

        # Optional company filter
        if company:
            company_lower = company.lower()
            chunks = [c for c in chunks if company_lower in c.get("company", "").lower()]

        if not chunks:
            return []

        # Build index if needed (invalidated on company filter subset)
        texts = [c["text"] for c in chunks]
        tf_list, idf = _build_tfidf_index(texts)

        query_tokens = _tokenize(query)
        scored: list[tuple[float, dict]] = []
        for i, chunk in enumerate(chunks):
            doc_len = len(_tokenize(chunk["text"]))
            score = _tfidf_score(query_tokens, tf_list[i], idf, doc_len)
            scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        seen_texts: set[str] = set()
        for score, chunk in scored[: self.top_k * 2]:
            text_key = chunk["text"][:100]
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)
            results.append({**chunk, "score": round(score, 6)})
            if len(results) >= self.top_k:
                break

        return results

    def keyword_search(self, keyword: str, limit: int = 10) -> list[dict]:
        """Simple keyword-based chunk search (delegates to the DB)."""
        return self._db.search_chunks(keyword, limit=limit)
