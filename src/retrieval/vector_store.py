"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Vector Store (ChromaDB + sentence-transformers)              ║
║  src/retrieval/vector_store.py                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Why sentence-transformers Instead of OpenAI Embeddings?
──────────────────────────────────────────────────────────────────
OpenAI text-embedding-3-small costs $0.00002 per 1K tokens.
For learning/development, sentence-transformers runs LOCALLY:
  - Zero API cost, no key required, no network latency after first download
  - all-MiniLM-L6-v2 (~90MB) downloads once, cached permanently on your machine
  - Produces 384-dim vectors — excellent quality for English regulatory text
  - Runs in ~5ms per chunk on CPU (vs ~100ms round-trip to OpenAI)

The swap is one line in the config — the VectorStore interface is identical.

CONCEPT: Embedding Dimensions
───────────────────────────────
all-MiniLM-L6-v2 → 384 dimensions
OpenAI text-embedding-3-small → 1,536 dimensions
OpenAI text-embedding-3-large → 3,072 dimensions

More dimensions = potentially finer distinctions, but diminishing returns.
For English regulatory text, 384 dims is sufficient. ChromaDB's HNSW index
handles any dimension count.

INTERVIEW TALKING POINT:
  "In production I'd use OpenAI or Cohere embeddings for best quality.
  During development I used sentence-transformers — same transformer
  architecture running locally, zero cost. The swap is one config line
  because the embedding logic is abstracted behind the VectorStore."
"""

import os
import logging
from pathlib import Path
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# ── Singleton model cache ─────────────────────────────────────────────────────
# CONCEPT: Loading a sentence-transformers model takes ~1-2 seconds.
# We cache it in a module-level dict so the load happens exactly once
# at startup, not on every embed call. Same pattern as production ML serving.
_model_cache: dict = {}


def _get_embedding_model(model_name: str):
    """Load (or return cached) sentence-transformers model."""
    if model_name not in _model_cache:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {model_name}")
        logger.info("  First run: downloading from HuggingFace if not cached (~90MB)...")
        _model_cache[model_name] = SentenceTransformer(model_name)
        dim = _model_cache[model_name].get_sentence_embedding_dimension()
        logger.info(f"  Model ready. Embedding dimension: {dim}")
    return _model_cache[model_name]


class VectorStore:
    """
    ChromaDB vector store backed by local sentence-transformers embeddings.
    No OpenAI key required.
    """

    def __init__(
        self,
        persist_dir: str = "./data/chromadb",
        collection_name: str = "policy_documents",
    ):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model_name = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

        # Build the ChromaDB-compatible embedding function wrapper
        from chromadb.utils.embedding_functions import EmbeddingFunction

        model_name = self.embedding_model_name

        class LocalEmbeddingFn(EmbeddingFunction):
            """
            CONCEPT: Adapter Pattern
            ─────────────────────────
            ChromaDB expects an EmbeddingFunction with a __call__(texts) → vectors interface.
            We wrap our sentence-transformers model in this adapter so ChromaDB can
            call it automatically during add() and query() operations.
            """
            def __call__(self, input: list[str]) -> list[list[float]]:
                model = _get_embedding_model(model_name)
                embeddings = model.encode(input, normalize_embeddings=True)
                return embeddings.tolist()

        self.embedding_fn = LocalEmbeddingFn()

        # CONCEPT: PersistentClient — ChromaDB saves all data to disk.
        # Vectors and the HNSW index survive process restarts.
        # The data directory is ./data/chromadb by default.
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )

        # get_or_create: safe to call on every startup
        # hnsw:space=cosine → distances are cosine-based (0=identical, 1=orthogonal)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(
            f"VectorStore ready — '{collection_name}' has {self.collection.count()} chunks."
        )

    def add_documents(self, chunks: list) -> None:
        """
        Embed and store chunks in ChromaDB.

        CONCEPT: Upsert for Idempotency
        ────────────────────────────────
        We use upsert() not add(). If you re-ingest the same document,
        existing chunks are overwritten, not duplicated. Safe to run twice.

        CONCEPT: Batch Processing
        ──────────────────────────
        sentence-transformers is most efficient encoding texts in batches —
        it processes the whole batch as a single matrix operation.
        We batch at 256 chunks to balance memory and throughput.
        """
        if not chunks:
            return

        BATCH_SIZE = 256
        total = len(chunks)
        logger.info(f"Embedding {total} chunks with '{self.embedding_model_name}'...")

        for i in range(0, total, BATCH_SIZE):
            batch = chunks[i: i + BATCH_SIZE]
            ids = [f"{c.doc_id}-{i + j}" for j, c in enumerate(batch)]
            documents = [c.content for c in batch]
            metadatas = []
            for j, c in enumerate(batch):
                meta = {k: str(v) for k, v in c.metadata.items()}
                meta["chunk_id"] = ids[j]   # Store the stable ID in metadata for RRF
                metadatas.append(meta)

            # ChromaDB calls self.embedding_fn automatically on `documents`
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            logger.info(
                f"  Stored batch {i // BATCH_SIZE + 1} / {(total + BATCH_SIZE - 1) // BATCH_SIZE}"
            )

        logger.info(f"Done. Collection now has {self.collection.count()} total chunks.")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Find the top_k chunks most semantically similar to the query.

        CONCEPT: Query-Time Embedding
        ──────────────────────────────
        The query is embedded with the SAME model used at ingestion.
        If you use a different model at query time, vectors are in
        different spaces and similarity scores are meaningless. This
        is a common mistake when switching embedding providers.
        """
        if self.collection.count() == 0:
            logger.warning("VectorStore is empty — run ingestion first.")
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            # ChromaDB cosine distance: 0=identical, 1=orthogonal
            # Convert to similarity score (higher = more similar)
            similarity = round(max(0.0, 1.0 - dist), 4)
            chunks.append({
                "content": doc,
                "metadata": meta,
                "similarity": similarity,
                "retriever": "dense"
            })

        return chunks

    def get_by_source(self, source_filename: str) -> list[dict]:
        """
        Retrieve ALL chunks from a specific source document.
        Used by ChangeDetector for full-document semantic diffing.

        CONCEPT: ChromaDB Metadata Filtering
        ──────────────────────────────────────
        ChromaDB supports WHERE clauses on metadata — like SQL but for vectors.
        This fetches only chunks where metadata["source"] == source_filename.
        """
        results = self.collection.get(
            where={"source": source_filename},
            include=["documents", "metadatas"]
        )
        if not results["documents"]:
            logger.warning(f"No chunks found for source: '{source_filename}'")
            return []

        return [
            {"content": doc, "metadata": meta}
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed texts and return raw float vectors.
        Used by ChangeDetector which needs vectors directly for cosine diff math.
        """
        model = _get_embedding_model(self.embedding_model_name)
        embeddings = model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()
