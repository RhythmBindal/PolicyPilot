<div align="center">

# ⚖️ PolicyPilot

### Multi-Agent Regulatory Intelligence System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-FF6B35?style=flat)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-7C3AED?style=flat)](https://www.trychroma.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.112-009688?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-Free%20Tier-4285F4?style=flat&logo=google)](https://aistudio.google.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Ask complex questions across regulatory documents. Get cited, structured answers — with semantic change detection between policy versions.**

[Features](#features) • [Architecture](#architecture) • [Quickstart](#quickstart) • [How It Works](#how-it-works) • [API Reference](#api-reference)

</div>

---

## The Problem

A compliance analyst at a bank has 50 regulatory PDFs — RBI circulars, SEBI notifications, FEMA guidelines — each hundreds of pages long. Someone asks: *"What changed in the related-party transaction disclosure requirements between 2023 and 2024?"* Reading manually takes days. PolicyPilot answers in under 15 seconds, with citations.

## Features

- **Hybrid Search** — Dense (semantic) + Sparse (BM25 keyword) retrieval fused with Reciprocal Rank Fusion. Catches both paraphrases *and* exact clause references
- **Semantic Diffing** — Compares document versions using cosine similarity between embeddings to distinguish genuine rule changes from cosmetic rewording
- **Multi-Agent DAG** — LangGraph orchestrates 4 specialised agents with parallel execution, cutting latency vs. a serial chain
- **Structured Citations** — Every claim in the output is grounded in a retrieved chunk with source file and page number
- **100% Free to Run** — Google Gemini free tier (1,500 req/day) + local sentence-transformers embeddings. No OpenAI key needed

---

## Architecture

```
                    ┌─────────────────────────────────────────────────────┐
                    │            PolicyPilot  —  LangGraph DAG            │
                    └─────────────────────────────────────────────────────┘

  User Query
      │
      ▼
┌─────────────┐
│  Retriever  │  Query expansion (3 LLM variants) → Hybrid search → RRF fusion
│    Agent    │  ChromaDB (dense) + BM25 (sparse) → top-K chunks
└──────┬──────┘
       │
       ├─────────────────────────────┐
       │                             │  (parallel)
       ▼                             ▼
┌─────────────┐             ┌─────────────────┐
│  Cross-Ref  │             │ Change Detector │  ← only when v1 + v2 provided
│    Agent    │             │     Agent       │    Cosine similarity matrix diff
└──────┬──────┘             └────────┬────────┘
       │                             │
       └──────────┬──────────────────┘
                  ▼
          ┌───────────────┐
          │ Report Writer │  Synthesises all inputs → PolicyBrief
          │    Agent      │  Citations · Risk flags · Confidence score
          └───────────────┘
                  │
                  ▼
         Markdown Report
```

### Retrieval: Why Hybrid?

| | Dense (ChromaDB) | Sparse (BM25) | Hybrid (RRF) |
|---|---|---|---|
| **Good at** | Paraphrases, conceptual queries | Exact terms, clause numbers, acronyms | Both |
| **Misses** | "Section 7(a)(iii)" exact matches | "What are RPT obligations?" concepts | — |
| **Score scale** | 0–1 (cosine sim) | 0–30+ (raw BM25) | Rank-position only ✓ |

RRF formula: `score(doc) = Σ weight / (k + rank)` — scale-invariant, rewards docs appearing in both lists.

### Semantic Diffing

Unlike `git diff` (textual), PolicyPilot does **semantic diffing**:

1. Embed all chunks from v1 and v2 into vector space
2. Compute cosine similarity matrix: `sim = v2_norm @ v1_norm.T`
3. Classify each v2 chunk:
   - `≥ 0.92` → Same rule, wording changed (skip)
   - `0.70–0.92` → Rule meaningfully changed (flag for review)
   - `< 0.70` → New content, no v1 equivalent (added requirement)
4. v1 chunks with no v2 match → deleted requirements

---

## Quickstart

### Prerequisites
- Python 3.11+
- A free Google API key from [aistudio.google.com](https://aistudio.google.com) (no card required, 1,500 req/day free)

### Install

```bash
git clone https://github.com/rhythmbindal/PolicyPilot.git
cd PolicyPilot

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
# Edit .env — set GOOGLE_API_KEY=AIzaSy...
```

### Ingest your documents

```bash
# Place regulatory PDFs in data/raw/
cp /path/to/your/pdfs/*.pdf data/raw/

python scripts/ingest.py --dir ./data/raw --version v1
# First run downloads the embedding model (~90MB, one-time)
```

### Run

```bash
# Terminal 1 — API server
uvicorn src.api.main:app --reload

# Terminal 2 — UI
streamlit run app/streamlit_app.py
# Opens at http://localhost:8501
```

### Or with Docker

```bash
cp .env.example .env   # add GOOGLE_API_KEY
docker-compose up --build
# API: http://localhost:8000   UI: http://localhost:8501
```

---

## How It Works

### 1 · RetrieverAgent

Before searching, the LLM generates 3 query variants to bridge vocabulary gaps:

> *"What are RPT disclosure requirements?"*
> → *"related party transaction reporting obligations SEBI"*
> → *"RPT disclosure annual report listed companies"*
> → *"board approval related party transactions regulation 23"*

Each variant searches both ChromaDB and BM25. Results are pooled, deduplicated, and fused with RRF.

### 2 · CrossRefAgent

Reads retrieved chunks and maps relationships between clauses across different documents — where two circulars reference each other, where definitions align or conflict. Uses `with_structured_output()` to return a typed `CrossReferenceResult` Pydantic object.

### 3 · ChangeDetectorAgent *(optional — only when v1 + v2 provided)*

Performs semantic diffing between two document versions. The compliance team sees only genuinely changed rules, not cosmetic rewording. A 400-page spec update might have only 12 chunks where the actual obligations changed.

### 4 · ReportWriterAgent

Synthesises all prior outputs into a `PolicyBrief` with:
- Executive summary (2–3 sentences answering the query directly)
- Key findings (each grounded in a retrieved source)
- Citations with page numbers and supporting quotes
- Risk flags (conflicts, gaps, ambiguities)
- Confidence level (HIGH / MEDIUM / LOW with reasoning)

---

## Project Structure

```
policypilot/
├── app/
│   └── streamlit_app.py        # Streamlit UI
├── data/
│   ├── raw/                    # Place input PDFs here
│   ├── processed/              # BM25 index (auto-generated)
│   └── chromadb/               # Vector store (auto-generated)
├── scripts/
│   └── ingest.py               # CLI: ingest PDFs into indexes
├── src/
│   ├── agents/
│   │   ├── state.py            # LangGraph shared state (TypedDict)
│   │   ├── retriever_agent.py  # Agent 1: hybrid search + query expansion
│   │   ├── cross_referencer.py # Agent 2: cross-document clause mapping
│   │   ├── change_detector.py  # Agent 3: semantic diff between versions
│   │   └── report_writer.py    # Agent 4: synthesis → PolicyBrief
│   ├── api/
│   │   └── main.py             # FastAPI: /health, /ingest, /query
│   ├── graph/
│   │   └── pipeline.py         # LangGraph StateGraph + conditional routing
│   ├── ingestion/
│   │   ├── loader.py           # PDFLoader (pdfplumber)
│   │   └── chunker.py          # RecursiveChunker
│   └── retrieval/
│       ├── vector_store.py     # ChromaDB wrapper
│       ├── bm25_store.py       # BM25 wrapper
│       └── hybrid.py           # HybridRetriever + RRF
├── tests/
│   └── test_retrieval.py       # 15 unit tests (no API key needed)
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
└── requirements.txt
```

---

## API Reference

### `GET /health`
```json
{ "status": "healthy", "vector_store_size": 1240 }
```

### `POST /ingest`
```json
// Request
{ "directory": "./data/raw", "version": "v1" }

// Response
{ "message": "Successfully ingested 45 pages as 230 chunks.", "documents_loaded": 45, "chunks_created": 230 }
```

### `POST /query`
```json
// Request
{
  "query": "What are disclosure requirements for related-party transactions?",
  "session_id": "optional-uuid",
  "v1_document": "SEBI_2023.pdf",   // optional: enables change detection
  "v2_document": "SEBI_2024.pdf"    // optional: enables change detection
}

// Response
{
  "final_report": "# Policy Intelligence Brief\n...",
  "session_id": "...",
  "retrieved_count": 8
}
```

---

## Running Tests

```bash
# Unit tests — no API key needed, runs in <1 second
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| Agent orchestration | LangGraph | DAG model enables parallel execution + conditional routing |
| Vector store | ChromaDB | Local persistence, HNSW index, metadata filtering |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | Local, free, 384-dim, excellent English quality |
| Keyword retrieval | BM25 (rank-bm25) | Exact term matching for clause numbers and acronyms |
| LLM | Google Gemini 1.5 Flash | Free tier (1,500 req/day), fast, strong reasoning |
| API | FastAPI | Async, auto-docs, Pydantic validation |
| UI | Streamlit | Rapid prototyping for AI apps |

---

## Key Design Decisions

**Why LangGraph over a simple chain?** The retriever must run first, but cross-referencing and change detection are independent — they run in parallel. LangGraph's DAG expresses this naturally. A serial chain would add unnecessary latency.

**Why hybrid retrieval?** Regulatory documents have dense terminology (clause numbers, defined acronyms) that semantic search alone misses. BM25 catches exact matches; dense search handles paraphrases. RRF merges both without score normalisation issues.

**Why semantic diffing?** Regulators often reissue documents with extensive rewording that preserves the underlying rules. Text diff flags everything; semantic diff flags only genuine rule changes — the difference between noise and signal for a compliance team.

---

## License

MIT — see [LICENSE](LICENSE)

---

<div align="center">
Built by <a href="https://github.com/rhythmbindal">Rhythm Bindal</a> · <a href="https://linkedin.com/in/rhythmbindal">LinkedIn</a>
</div>
