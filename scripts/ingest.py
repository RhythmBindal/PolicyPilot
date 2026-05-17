"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Document Ingestion CLI                                       ║
║  scripts/ingest.py                                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run this ONCE to load your regulatory PDFs into ChromaDB + BM25 index.
After ingestion, start the FastAPI server to query them.

Usage:
  python scripts/ingest.py --dir ./data/raw --version v1

  # Re-ingest after adding new documents
  python scripts/ingest.py --dir ./data/raw --version v2

  # Preview what will be ingested (dry run)
  python scripts/ingest.py --dir ./data/raw --dry-run

CONCEPT: Why a Separate Ingestion Step?
──────────────────────────────────────────
Many RAG systems try to ingest on every startup — slow and wasteful.
Better pattern: ingest once, persist the index, query many times.

Think of ChromaDB as your "pre-compiled" knowledge base:
  - Ingest = compile (expensive, done once)
  - Query = execute (fast, done thousands of times)

This mirrors how production systems work:
  - Batch job runs nightly to ingest new documents
  - API serves real-time queries against the pre-built index

INTERVIEW TALKING POINT:
  "I separated ingestion from querying. Ingestion runs as a batch job
  whenever new regulatory circulars are published. The API only reads
  from the pre-built index, so query latency is consistent regardless
  of how many documents are in the corpus."
"""

import os
import sys
import argparse
import logging
import time

# Add project root to path so we can import src.*
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.ingestion.loader import PDFLoader
from src.ingestion.chunker import RecursiveChunker
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="PolicyPilot document ingestion tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest all PDFs from data/raw, label them version v1
  python scripts/ingest.py --dir ./data/raw --version v1

  # Ingest a second version of the documents (for change detection)
  python scripts/ingest.py --dir ./data/raw_v2 --version v2

  # Preview without writing anything
  python scripts/ingest.py --dir ./data/raw --dry-run
        """
    )
    parser.add_argument(
        "--dir",
        default="./data/raw",
        help="Directory containing PDF files to ingest (default: ./data/raw)"
    )
    parser.add_argument(
        "--version",
        default="v1",
        choices=["v1", "v2", "v3"],
        help="Version label for these documents — used in change detection (default: v1)"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Target chunk size in characters (default: 500)"
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Overlap between consecutive chunks in characters (default: 50)"
    )
    parser.add_argument(
        "--chroma-dir",
        default=os.environ.get("CHROMA_PERSIST_DIR", "./data/chromadb"),
        help="ChromaDB persistence directory"
    )
    parser.add_argument(
        "--bm25-path",
        default="./data/processed/bm25_index.pkl",
        help="Path to save the BM25 index pickle"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan PDFs and show stats without actually writing to the index"
    )
    return parser.parse_args()


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║  PolicyPilot  —  Document Ingestion                         ║
╚══════════════════════════════════════════════════════════════╝
""")


def check_env():
    """Verify required environment variables are set."""
    if not os.environ.get("GOOGLE_API_KEY"):
        logger.error("GOOGLE_API_KEY not set.")
        logger.error("  1. Get a free key at: https://aistudio.google.com → 'Get API key'")
        logger.error("  2. Run: cp .env.example .env")
        logger.error("  3. Edit .env and set GOOGLE_API_KEY=AIzaSy...")
        sys.exit(1)


def main():
    print_banner()
    args = parse_args()
    check_env()

    logger.info(f"📂 Source directory : {args.dir}")
    logger.info(f"🏷️  Version label    : {args.version}")
    logger.info(f"✂️  Chunk size       : {args.chunk_size} chars (overlap: {args.chunk_overlap})")
    if args.dry_run:
        logger.info("🔍 DRY RUN — no data will be written")

    # ── Step 1: Load PDFs ─────────────────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("Step 1/3  →  Loading PDFs")

    start = time.time()
    loader = PDFLoader(version=args.version)

    try:
        documents = loader.load_directory(args.dir)
    except FileNotFoundError:
        logger.error(f"Directory not found: {args.dir}")
        sys.exit(1)

    if not documents:
        logger.warning(f"No PDFs found in {args.dir}. Add PDFs to the directory and retry.")
        sys.exit(0)

    load_time = time.time() - start
    logger.info(f"✅ Loaded {len(documents)} pages from PDF(s) in {load_time:.1f}s")

    # Show per-file breakdown
    sources = {}
    for doc in documents:
        sources[doc.source] = sources.get(doc.source, 0) + 1
    for source, page_count in sources.items():
        logger.info(f"   📄 {os.path.basename(source)}  ({page_count} pages)")

    # ── Step 2: Chunk ─────────────────────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("Step 2/3  →  Chunking documents")

    start = time.time()
    chunker = RecursiveChunker(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    chunks = chunker.chunk_documents(documents)
    chunk_time = time.time() - start

    logger.info(f"✅ Created {len(chunks)} chunks in {chunk_time:.1f}s")
    if chunks:
        avg_len = sum(len(c.content) for c in chunks) / len(chunks)
        logger.info(f"   Average chunk length: {avg_len:.0f} chars")

    if args.dry_run:
        logger.info("━" * 50)
        logger.info("DRY RUN complete — no data written.")
        logger.info(f"Would write {len(chunks)} chunks to ChromaDB and BM25 index.")
        return

    # ── Step 3: Index ─────────────────────────────────────────────────────────
    logger.info("━" * 50)
    logger.info("Step 3/3  →  Building indexes")

    # 3a: Vector store (ChromaDB + OpenAI embeddings)
    logger.info("   [3a] Embedding and storing in ChromaDB...")
    logger.info("        (Uses local sentence-transformers — first run loads model, then fast)")
    start = time.time()

    vector_store = VectorStore(
        persist_dir=args.chroma_dir,
        collection_name=os.environ.get("CHROMA_COLLECTION_NAME", "policy_documents")
    )

    existing = vector_store.collection.count()
    if existing > 0:
        logger.info(f"        ⚠️  ChromaDB already has {existing} chunks — new chunks will be added (deduplication by ID)")

    vector_store.add_documents(chunks)
    embed_time = time.time() - start
    new_total = vector_store.collection.count()
    logger.info(f"   ✅ ChromaDB now contains {new_total} chunks ({embed_time:.1f}s)")

    # 3b: BM25 index
    logger.info("   [3b] Building BM25 keyword index...")
    start = time.time()

    # BM25 indexes ALL chunks currently in the corpus
    # (we fetch them all from the vector store for consistency)
    all_results = vector_store.collection.get(include=["documents", "metadatas"])
    bm25_docs = [
        {"content": doc, "metadata": meta}
        for doc, meta in zip(all_results["documents"], all_results["metadatas"])
    ]

    bm25_store = BM25Store(index_path=args.bm25_path)
    bm25_store.build_index(bm25_docs)
    bm25_time = time.time() - start
    logger.info(f"   ✅ BM25 index built over {len(bm25_docs)} chunks ({bm25_time:.1f}s)")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = load_time + chunk_time + embed_time + bm25_time
    logger.info("━" * 50)
    logger.info("🎉 Ingestion complete!")
    logger.info(f"   Total time    : {total_time:.1f}s")
    logger.info(f"   Pages loaded  : {len(documents)}")
    logger.info(f"   Chunks created: {len(chunks)}")
    logger.info(f"   ChromaDB size : {new_total} chunks")
    logger.info(f"   BM25 index    : {args.bm25_path}")
    logger.info("")
    logger.info("Next step: start the API server:")
    logger.info("  uvicorn src.api.main:app --reload")
    logger.info("")
    logger.info("Then launch the Streamlit UI:")
    logger.info("  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
