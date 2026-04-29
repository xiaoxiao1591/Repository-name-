# Financial Report QA Agent

An AI-driven financial report question-answering agent with PDF/Markdown
parsing, structured financial database construction, NL2SQL querying, and
TF-IDF-based report retrieval.

---

## Features

| Capability | Details |
|---|---|
| **PDF parsing** | Extracts text and tables from PDF financial reports via `pdfplumber` |
| **Markdown parsing** | Parses GitHub-flavoured Markdown reports, extracts tables and sections |
| **Structured database** | SQLite schema with `reports`, `financial_metrics`, and `report_chunks` tables |
| **NL2SQL** | Translates natural-language questions to safe SQL SELECT statements using OpenAI |
| **TF-IDF retrieval** | Pure-Python in-memory TF-IDF index for relevant passage retrieval |
| **Answer synthesis** | LLM synthesises a final answer from SQL results + retrieved passages |
| **CLI** | `finqa ingest / query / list` commands |

---

## Architecture

```
src/
├── agent.py               # Orchestrator (parse → ingest → NL2SQL → retrieve → answer)
├── cli.py                 # CLI entry-point (finqa)
├── models.py              # Shared data models (ParsedReport, FinancialMetric, ReportChunk)
├── parsers/
│   ├── pdf_parser.py      # pdfplumber-based PDF parser
│   └── markdown_parser.py # markdown + BeautifulSoup Markdown parser
├── database/
│   ├── schema.py          # SQLite DDL + human-readable schema for NL2SQL prompt
│   └── builder.py         # DatabaseBuilder (connect, ingest, query helpers)
├── nl2sql/
│   └── converter.py       # NL2SQLConverter (OpenAI chat completions + safety guard)
└── retrieval/
    └── retriever.py       # TF-IDF retriever + keyword fallback
```

---

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

---

## Quick Start

### Ingest a report

```bash
# Markdown report
finqa ingest path/to/annual_report_2023.md

# PDF report
finqa ingest path/to/10k_2023.pdf
```

### Ask a question

```bash
finqa query "What was the total revenue in fiscal year 2023?"

# Restrict to a specific company
finqa query "What is the net income?" --company "Acme Corp"

# Output full JSON (SQL, passages, answer)
finqa query "Show me EBITDA" --json
```

### List ingested reports

```bash
finqa list
```

---

## Programmatic Usage

```python
from src.agent import FinancialReportAgent

with FinancialReportAgent(db_path="reports.db") as agent:
    # Ingest reports
    agent.ingest("annual_report_2023.md")
    agent.ingest("q3_2023.pdf")

    # Query
    result = agent.query("What was net income in FY2023?")
    print(result["answer"])

    # List all ingested reports
    for r in agent.list_reports():
        print(r["company"], r["period"])
```

---

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

---

## Configuration

| Env variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required for LLM features)* | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model used for NL2SQL and synthesis |
| `DB_PATH` | `financial_reports.db` | SQLite database file path |

Without an API key the agent runs in **offline mode**: SQL results and
retrieved text passages are returned directly without LLM synthesis.
