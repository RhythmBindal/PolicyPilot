"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — FastAPI Backend                                              ║
║  src/api/main.py                                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: FastAPI — Why It's the Standard for AI APIs
──────────────────────────────────────────────────────
FastAPI is the most popular Python web framework for AI/ML services because:

1. ASYNC: Built on asyncio — handles many concurrent requests without blocking.
   Critical when your endpoint calls LLM APIs (which take 2-10 seconds).
   Flask is synchronous — while it waits for the LLM, it can't serve other requests.

2. AUTOMATIC DOCS: FastAPI auto-generates Swagger UI at /docs and ReDoc at /redoc.
   Your API is self-documenting. No extra work.

3. PYDANTIC VALIDATION: Request/response bodies are Pydantic models.
   FastAPI validates inputs automatically and returns clear 422 errors for bad input.
   No manual validation code needed.

4. TYPE HINTS: Python type hints are used everywhere, making the code
   self-documenting and IDE-friendly.

CONCEPT: Dependency Injection
───────────────────────────────
FastAPI has a `Depends()` system for dependency injection.
We use it to share the pipeline (which is expensive to initialise)
across all requests without re-creating it every time.

The pipeline (VectorStore, BM25, LangGraph) is built ONCE at startup
and shared across all requests via FastAPI's lifespan context.

INTERVIEW QUESTION: "How did you handle concurrency in your API?"
  "FastAPI is async by default. Each request runs in a coroutine.
  The expensive parts (LLM calls, ChromaDB search) are I/O-bound,
  so they work naturally with async. For truly CPU-bound operations,
  I'd use FastAPI's run_in_executor to offload to a thread pool."
"""

import os
import logging
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid import HybridRetriever
from src.graph.pipeline import build_pipeline, run_query
from src.ingestion.loader import PDFLoader
from src.ingestion.chunker import RecursiveChunker

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# ── Global state (shared across requests) ────────────────────────────────────
_pipeline = None
_vector_store = None
_bm25_store = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    CONCEPT: FastAPI Lifespan Events
    ──────────────────────────────────
    Code before `yield` runs at STARTUP — initialise expensive resources once.
    Code after `yield` runs at SHUTDOWN — clean up connections.

    This replaces the old @app.on_event("startup") pattern.
    """
    global _pipeline, _vector_store, _bm25_store

    logger.info("Initialising PolicyPilot pipeline...")

    _vector_store = VectorStore(
        persist_dir=os.environ.get("CHROMA_PERSIST_DIR", "./data/chromadb"),
        collection_name=os.environ.get("CHROMA_COLLECTION_NAME", "policy_documents"),
    )
    _bm25_store = BM25Store(
        index_path="./data/processed/bm25_index.pkl"
    )

    # Try loading existing BM25 index
    try:
        _bm25_store._load_index()
    except FileNotFoundError:
        logger.warning("No BM25 index found. Ingest documents first via /ingest.")

    retriever = HybridRetriever(_vector_store, _bm25_store)
    _pipeline = build_pipeline(retriever, _vector_store)

    logger.info("Pipeline ready.")
    yield  # ← App runs here

    logger.info("Shutting down PolicyPilot.")


app = FastAPI(
    title="PolicyPilot",
    description="Multi-Agent Regulatory Intelligence System",
    version="1.0.0",
    lifespan=lifespan
)

# Allow Streamlit UI to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],  # Streamlit default port
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=5, description="Your regulatory query")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    v1_document: str = Field(default="", description="Filename of old doc version")
    v2_document: str = Field(default="", description="Filename of new doc version")


class QueryResponse(BaseModel):
    final_report: str
    session_id: str
    retrieved_count: int


class IngestRequest(BaseModel):
    directory: str = Field(default="./data/raw", description="Path to PDF directory")
    version: str = Field(default="v1", description="Document version label")


class IngestResponse(BaseModel):
    message: str
    documents_loaded: int
    chunks_created: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Quick health check. Returns 200 if the service is running."""
    return {
        "status": "healthy",
        "vector_store_size": _vector_store.collection.count() if _vector_store else 0
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Load PDFs from a directory, chunk them, and store in vector + BM25 index.
    Call this once after adding new PDFs to data/raw/.
    """
    try:
        loader = PDFLoader(version=request.version)
        docs = loader.load_directory(request.directory)
        if not docs:
            raise HTTPException(status_code=400, detail="No PDFs found in directory.")

        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_documents(docs)

        # Store in vector database
        _vector_store.add_documents(chunks)

        # Build / rebuild BM25 index
        bm25_docs = [{"content": c.content, "metadata": c.metadata} for c in chunks]
        _bm25_store.build_index(bm25_docs)

        return IngestResponse(
            message=f"Successfully ingested {len(docs)} pages as {len(chunks)} chunks.",
            documents_loaded=len(docs),
            chunks_created=len(chunks)
        )
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Run a regulatory query through the full multi-agent pipeline.

    Agents run in order:
      1. Retriever (hybrid search)
      2. Cross-Referencer + Change-Detector (parallel)
      3. Report Writer
    """
    if not _pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialised.")

    try:
        final_state = run_query(
            app=_pipeline,
            query=request.query,
            session_id=request.session_id,
            v1_path=request.v1_document,
            v2_path=request.v2_document,
        )

        return QueryResponse(
            final_report=final_state.get("final_report", "No report generated."),
            session_id=request.session_id,
            retrieved_count=len(final_state.get("retrieved_chunks", []))
        )
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
