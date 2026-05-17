"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Retrieval Tests                                              ║
║  tests/test_retrieval.py                                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: How to Test an AI System
───────────────────────────────────
Testing an AI/ML pipeline is different from testing normal software.
You can't do `assert result == "exact string"` because LLM outputs vary.

Instead, you test PROPERTIES and CONTRACTS:
  - Does the retriever return the right NUMBER of results?
  - Are scores in the expected RANGE (0-1)?
  - Does the chunker PRESERVE all content (no data loss)?
  - Does RRF produce HIGHER scores for items ranked high in BOTH lists?

CONCEPT: Mocking vs Integration Testing
─────────────────────────────────────────
UNIT TEST (what this file mostly does):
  - Isolate one component (BM25Store, HybridRetriever)
  - Mock its dependencies (OpenAI API, ChromaDB)
  - Fast (milliseconds), no API keys needed, runs in CI/CD
  - Tests: "does my code logic work?"

INTEGRATION TEST (see test_integration.py):
  - Test the full pipeline with real dependencies
  - Needs real API keys, ChromaDB running
  - Slow (10-30 seconds), but catches real-world failures
  - Tests: "does the system work end-to-end?"

WHY THIS MATTERS FOR INTERVIEWS:
  "When asked 'how did you ensure your system worked?', don't just say
   'I tested it manually.' Say: 'I wrote unit tests with mocked
   dependencies to verify core logic, and integration tests to catch
   real-world failures like API timeouts and data format mismatches.'"

Run all tests with:
  pytest tests/ -v

Run with coverage:
  pytest tests/ -v --cov=src --cov-report=term-missing
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures — reusable test data
# CONCEPT: pytest fixtures (@pytest.fixture) are functions that create
#   test data or objects that multiple tests can share.
#   The fixture name becomes a parameter in the test function.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_documents():
    """A small set of fake documents for testing."""
    return [
        {
            "content": "The reporting entity must file a Suspicious Activity Report within 7 days.",
            "metadata": {"source": "AML_guidelines.pdf", "page_number": 3, "doc_id": "aml-3", "version": "v1"}
        },
        {
            "content": "KYC verification is mandatory for all customers with transactions exceeding ₹50,000.",
            "metadata": {"source": "AML_guidelines.pdf", "page_number": 5, "doc_id": "aml-5", "version": "v1"}
        },
        {
            "content": "Related party transactions must be disclosed in the annual report.",
            "metadata": {"source": "SEBI_circular.pdf", "page_number": 12, "doc_id": "sebi-12", "version": "v2"}
        },
        {
            "content": "Penalties for non-compliance with SEBI regulations range from ₹1 lakh to ₹25 crore.",
            "metadata": {"source": "SEBI_circular.pdf", "page_number": 18, "doc_id": "sebi-18", "version": "v2"}
        },
        {
            "content": "The board of directors shall review risk management policies quarterly.",
            "metadata": {"source": "RBI_guidelines.pdf", "page_number": 7, "doc_id": "rbi-7", "version": "v1"}
        },
    ]


# ─────────────────────────────────────────────────────────────────────────────
# BM25 Store Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBM25Store:
    """
    CONCEPT: What We're Testing Here
    ──────────────────────────────────
    BM25 is a pure math function — no external APIs.
    So these tests don't need mocking. We test:
      1. Index builds without errors
      2. Search returns the correct number of results
      3. Scores are valid (0 to 1, float)
      4. A directly relevant query scores HIGHER than an irrelevant query
      5. Save/load roundtrip (pickle serialisation)
    """

    def test_build_and_search(self, sample_documents, tmp_path):
        """BM25 should index documents and return scored results."""
        from src.retrieval.bm25_store import BM25Store

        store = BM25Store(index_path=str(tmp_path / "bm25.pkl"))
        store.build_index(sample_documents)

        results = store.search("suspicious activity report filing deadline", top_k=3)

        # Should return up to 3 results
        assert len(results) <= 3

        # Each result has expected keys
        for r in results:
            assert "content" in r
            assert "metadata" in r
            assert "score" in r    # BM25Store returns "score" (normalised to [0,1])

    def test_scores_are_normalised(self, sample_documents, tmp_path):
        """BM25 scores should be in [0, 1] range after normalisation."""
        from src.retrieval.bm25_store import BM25Store

        store = BM25Store(index_path=str(tmp_path / "bm25.pkl"))
        store.build_index(sample_documents)

        results = store.search("SEBI penalty non-compliance", top_k=5)

        for r in results:
            assert 0.0 <= r["score"] <= 1.0, (
                f"Score out of range: {r['score']}"
            )

    def test_relevant_query_scores_higher(self, sample_documents, tmp_path):
        """
        The document about SAR filings should score higher for a SAR query
        than a document about SEBI penalties.
        This tests that BM25 term weighting actually works.
        """
        from src.retrieval.bm25_store import BM25Store

        store = BM25Store(index_path=str(tmp_path / "bm25.pkl"))
        store.build_index(sample_documents)

        results = store.search("suspicious activity report 7 days", top_k=5)

        # Build a lookup: content snippet → score
        # Use content as key — more robust than relying on a fixed substring length
        score_map = {r["content"]: r["score"] for r in results}

        # Find results by checking if a known unique phrase appears in content
        sar_result = next((r for r in results if "Suspicious Activity Report" in r["content"]), None)
        sebi_result = next((r for r in results if "SEBI regulations" in r["content"]), None)

        assert sar_result is not None, "SAR document should appear in top-3 BM25 results"
        # SEBI doc may not appear at all (zero relevance to 'suspicious activity' query)
        sebi_score = sebi_result["score"] if sebi_result else 0.0
        assert sar_result["score"] > sebi_score, (
            "BM25: SAR document should score higher than SEBI penalty doc for SAR query"
        )

    def test_save_and_load(self, sample_documents, tmp_path):
        """BM25 index should survive a save/load roundtrip."""
        from src.retrieval.bm25_store import BM25Store

        index_path = str(tmp_path / "bm25.pkl")
        store1 = BM25Store(index_path=index_path)
        store1.build_index(sample_documents)
        results_before = store1.search("KYC verification", top_k=2)

        # Create a fresh store and load from disk
        store2 = BM25Store(index_path=index_path)
        store2._load_index()
        results_after = store2.search("KYC verification", top_k=2)

        # Should return same top result
        assert results_before[0]["content"] == results_after[0]["content"]

    def test_empty_query_returns_results(self, sample_documents, tmp_path):
        """Edge case: empty/stop-word-only query shouldn't crash."""
        from src.retrieval.bm25_store import BM25Store

        store = BM25Store(index_path=str(tmp_path / "bm25.pkl"))
        store.build_index(sample_documents)

        # Should not raise, just return empty or low-scored results
        try:
            results = store.search("", top_k=3)
            # If it returns results, they should be valid
            assert isinstance(results, list)
        except Exception as e:
            pytest.fail(f"Empty query raised exception: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Chunker Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestChunker:
    """
    CONCEPT: What to Test in Chunking
    ───────────────────────────────────
    Chunking is pure text processing — no external dependencies.
    Key invariants:
      1. Every word from the input appears in at least one chunk (no data loss)
      2. Chunks don't exceed chunk_size (with small tolerance for overlap)
      3. Short documents produce exactly 1 chunk
      4. Long documents produce multiple chunks
    """

    def _make_document(self, content, source="test.pdf"):
        """Helper to create a Document-like dict."""
        from src.ingestion.loader import Document
        return Document(
            content=content,
            source=source,
            page_number=1,
            doc_id=f"{source}-1",
            version="v1",
            metadata={"source": source, "page_number": 1}
        )

    def test_short_document_single_chunk(self):
        """A document shorter than chunk_size should produce exactly 1 chunk."""
        from src.ingestion.chunker import RecursiveChunker

        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        doc = self._make_document("Short regulatory text about KYC verification.")
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) == 1
        assert "KYC verification" in chunks[0].content

    def test_long_document_multiple_chunks(self):
        """A document much longer than chunk_size should produce multiple chunks."""
        from src.ingestion.chunker import RecursiveChunker

        # Create a document that's definitely >500 characters
        long_text = (
            "The reporting entity must comply with all AML requirements. "
            "KYC verification is mandatory for high-value transactions. "
            "Suspicious activity must be reported within 7 working days. "
            "The compliance officer is responsible for all filings. "
        ) * 10  # Repeat to make it very long (~2400 chars)

        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        doc = self._make_document(long_text)
        chunks = chunker.chunk_documents([doc])

        assert len(chunks) > 1, "Long document should produce multiple chunks"

    def test_no_data_loss(self):
        """
        CONCEPT: Content Preservation
        ───────────────────────────────
        This is the most important invariant: every word that went IN must
        appear somewhere in the chunks. We check by extracting unique words
        from all chunks and verifying the original words are covered.

        In practice, exact preservation is hard to verify due to overlap and
        separator handling, so we check that key terms from the input appear
        in at least one chunk.
        """
        from src.ingestion.chunker import RecursiveChunker

        key_terms = ["AML", "SEBI", "KYC", "penalty", "disclosure"]
        text = (
            "AML compliance is essential for financial institutions. "
            "SEBI has issued guidelines for disclosure requirements. "
            "KYC norms apply to all customers. "
            "The penalty for violations can include suspension of license. "
            "All findings must be disclosed in the annual report. "
        ) * 5

        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        doc = self._make_document(text)
        chunks = chunker.chunk_documents([doc])

        all_chunk_text = " ".join(c.content for c in chunks)
        for term in key_terms:
            assert term in all_chunk_text, f"Key term '{term}' missing from all chunks!"

    def test_chunk_metadata_preserved(self):
        """Each chunk should retain source and page metadata from the parent document."""
        from src.ingestion.chunker import RecursiveChunker

        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        doc = self._make_document(
            "Long text for metadata test. " * 20,
            source="regulatory_doc.pdf"
        )
        chunks = chunker.chunk_documents([doc])

        for chunk in chunks:
            assert chunk.source == "regulatory_doc.pdf", "Source not preserved in chunk"
            assert chunk.page_number == 1, "Page number not preserved in chunk"


# ─────────────────────────────────────────────────────────────────────────────
# Reciprocal Rank Fusion Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRRF:
    """
    CONCEPT: Testing RRF Logic in Isolation
    ─────────────────────────────────────────
    We extract and test the RRF math directly, without running the full
    HybridRetriever. This is a common pattern: test business logic
    independently of infrastructure.

    RRF FORMULA: score(d) = Σ weight / (k + rank(d))
    Key properties to test:
      1. A document ranked #1 in BOTH lists should get the highest RRF score
      2. A document ranked #1 in only one list should score lower
      3. Scores are deterministic (same input = same output)
    """

    def _make_rrf_input(self, doc_ids: list[str], prefix: str) -> list[dict]:
        """
        Helper: create a ranked list of dicts with given doc_ids.
        IMPORTANT: we include chunk_id in metadata so that HybridRetriever's
        get_id() function returns the same stable ID regardless of content text.
        Without chunk_id, it falls back to hash(content[:100]) — and since dense
        and sparse lists have different content strings for the same logical doc,
        they'd hash differently and never be recognised as the same document.
        """
        return [
            {"content": f"regulatory content about {d}", "metadata": {"doc_id": d, "chunk_id": d}}
            for d in doc_ids
        ]

    def test_double_top_rank_wins(self):
        """
        CONCEPT: The Core RRF Property
        ────────────────────────────────
        If document A is #1 in dense results AND #1 in sparse results,
        it should have the highest fused score — higher than a document
        that's #1 in only one list.
        """
        from src.retrieval.hybrid import HybridRetriever

        # We'll call the private _reciprocal_rank_fusion method directly
        # This tests the math without needing ChromaDB or BM25
        retriever = HybridRetriever.__new__(HybridRetriever)  # Bypass __init__
        retriever.dense_weight = 0.6
        retriever.sparse_weight = 0.4
        retriever.RRF_K = 60

        # doc_A is #1 in both lists
        # doc_B is #1 in dense, but not in sparse
        # doc_C is #1 in sparse, but not in dense
        dense_results = self._make_rrf_input(["doc_A", "doc_B", "doc_D"], "dense")
        sparse_results = self._make_rrf_input(["doc_A", "doc_C", "doc_D"], "sparse")

        # _reciprocal_rank_fusion returns ALL merged results (no top_k arg);
        # the retrieve() method slices afterwards. Call directly here.
        fused = retriever._reciprocal_rank_fusion(dense_results, sparse_results)
        fused_ids = [r["metadata"]["doc_id"] for r in fused]

        # doc_A should be first
        assert fused_ids[0] == "doc_A", (
            f"Expected doc_A to be ranked first, got {fused_ids[0]}"
        )

    def test_rrf_scores_are_positive(self):
        """All fused_score values should be positive (since 1/(k+rank) > 0 always)."""
        from src.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.dense_weight = 0.6
        retriever.sparse_weight = 0.4
        retriever.RRF_K = 60
        dense = self._make_rrf_input(["A", "B", "C"], "dense")
        sparse = self._make_rrf_input(["A", "C", "D"], "sparse")

        fused = retriever._reciprocal_rank_fusion(dense, sparse)
        for r in fused:
            assert r["fused_score"] > 0

    def test_rrf_merges_unique_docs(self):
        """RRF should include docs that appear in only one retriever."""
        from src.retrieval.hybrid import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.dense_weight = 0.6
        retriever.sparse_weight = 0.4
        retriever.RRF_K = 60
        dense = self._make_rrf_input(["A", "B", "C", "D", "E"], "dense")
        sparse = self._make_rrf_input(["A", "F", "G", "H", "I"], "sparse")

        fused = retriever._reciprocal_rank_fusion(dense, sparse)
        fused_ids = {r["metadata"]["doc_id"] for r in fused}
        # Both dense-only and sparse-only docs should appear
        assert "B" in fused_ids   # Dense only
        assert "F" in fused_ids   # Sparse only
        # 5 dense + 5 sparse - 1 shared (A) = 9 unique docs
        assert len(fused) == 9, f"Expected 9 unique docs, got {len(fused)}: {fused_ids}"


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Diff Tests
# ─────────────────────────────────────────────────────────────────────────────

def _import_change_detector():
    """
    CONCEPT: Mocking Heavy Dependencies for Unit Tests
    ────────────────────────────────────────────────────
    change_detector.py imports langchain_anthropic at module level.
    For pure-math tests (cosine similarity, semantic diff logic),
    we don't need any LangChain code to actually run.

    We patch ONLY langchain_anthropic (the one missing dep). We do NOT
    mock langchain_core because that's already installed and needed by
    other parts of the import chain — mocking it breaks real imports.

    This technique (sys.modules pre-population) is standard in ML projects
    to keep unit tests runnable without all production dependencies installed.
    """
    import sys
    from unittest.mock import MagicMock

    # Only mock what isn't available — avoid clobbering real installed packages
    if "langchain_google_genai" not in sys.modules:
        sys.modules["langchain_google_genai"] = MagicMock()

    # Force re-import if the module was already cached without the mock
    if "src.agents.change_detector" in sys.modules:
        del sys.modules["src.agents.change_detector"]

    from src.agents import change_detector
    return change_detector


class TestSemanticDiff:
    """
    CONCEPT: Testing Cosine Similarity Logic
    ─────────────────────────────────────────
    The change detector uses numpy cosine similarity.
    We can test this with synthetic embeddings — no API calls needed.

    We create "embeddings" that are close (high similarity) or far (low)
    by building simple unit vectors with known dot products.
    """

    def test_identical_content_high_similarity(self):
        """
        Two embeddings that are nearly identical should score >= IDENTICAL_THRESHOLD (0.92).
        We simulate this with near-identical numpy vectors.
        """
        cd = _import_change_detector()
        IDENTICAL_THRESHOLD = cd.IDENTICAL_THRESHOLD

        # Nearly identical vectors (differ by small noise)
        v1 = np.array([1.0, 0.0, 0.0, 0.0])
        v2 = np.array([0.999, 0.001, 0.001, 0.0])

        v1_norm = v1 / np.linalg.norm(v1)
        v2_norm = v2 / np.linalg.norm(v2)
        similarity = float(np.dot(v1_norm, v2_norm))

        assert similarity >= IDENTICAL_THRESHOLD, (
            f"Expected similarity >= {IDENTICAL_THRESHOLD}, got {similarity}"
        )

    def test_different_content_low_similarity(self):
        """
        Two orthogonal embeddings should have similarity = 0 (no shared meaning).
        """
        cd = _import_change_detector()
        SIMILAR_THRESHOLD = cd.SIMILAR_THRESHOLD

        v1 = np.array([1.0, 0.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0, 0.0])  # Orthogonal

        v1_norm = v1 / np.linalg.norm(v1)
        v2_norm = v2 / np.linalg.norm(v2)
        similarity = float(np.dot(v1_norm, v2_norm))

        assert similarity < SIMILAR_THRESHOLD, (
            f"Expected similarity < {SIMILAR_THRESHOLD}, got {similarity}"
        )

    def test_semantic_diff_classifies_correctly(self):
        """
        _semantic_diff should classify pairs correctly based on similarity thresholds.
        We mock embeddings to control the outcome:
          - chunk 0 in v2 ≈ chunk 0 in v1 (identical → skip)
          - chunk 1 in v2 ≈ chunk 1 in v1 but differs (changed)
          - chunk 2 in v2 has no v1 match (added)
        """
        cd = _import_change_detector()
        _semantic_diff = cd._semantic_diff
        IDENTICAL_THRESHOLD = cd.IDENTICAL_THRESHOLD
        SIMILAR_THRESHOLD = cd.SIMILAR_THRESHOLD

        dim = 4
        v1_chunks = [
            {"content": "SAR must be filed in 7 days.", "metadata": {}},
            {"content": "KYC is mandatory for large transactions.", "metadata": {}},
        ]
        v2_chunks = [
            {"content": "SAR shall be submitted within seven days.", "metadata": {}},  # Similar to v1[0]
            {"content": "KYC is mandatory for transactions over ₹50k.", "metadata": {}},  # Similar to v1[1]
            {"content": "New digital onboarding framework introduced.", "metadata": {}},  # New content
        ]

        # Construct embeddings:
        # v1[0] and v2[0]: high similarity (0.95 → IDENTICAL)
        e_v1_0 = np.array([1.0, 0.0, 0.0, 0.0])
        e_v2_0 = np.array([0.975, 0.05, 0.0, 0.0])

        # v1[1] and v2[1]: medium similarity (0.80 → CHANGED)
        e_v1_1 = np.array([0.0, 1.0, 0.0, 0.0])
        e_v2_1 = np.array([0.0, 0.80, 0.60, 0.0])

        # v2[2]: no match in v1 (orthogonal → ADDED)
        e_v2_2 = np.array([0.0, 0.0, 0.0, 1.0])

        v1_embs = np.array([e_v1_0, e_v1_1])
        v2_embs = np.array([e_v2_0, e_v2_1, e_v2_2])

        changed_pairs, added_chunks, removed_chunks = _semantic_diff(
            v1_chunks, v1_embs, v2_chunks, v2_embs
        )

        # v2[1] should be in changed_pairs (similar but not identical to v1[1])
        assert len(changed_pairs) >= 1, "Expected at least one changed pair"

        # v2[2] should be in added_chunks (orthogonal to all v1)
        assert len(added_chunks) >= 1, "Expected at least one added chunk"


# ─────────────────────────────────────────────────────────────────────────────
# Integration Smoke Test (skipped if no OPENAI_API_KEY)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(
    not __import__("os").environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set — skipping integration test"
)
class TestIntegrationSmoke:
    """
    CONCEPT: Integration Test Guard
    ──────────────────────────────────
    These tests actually call the OpenAI API and ChromaDB.
    We skip them if OPENAI_API_KEY isn't set (e.g., in CI without secrets).

    The @pytest.mark.skipif decorator lets you define conditions under
    which a test should be skipped rather than failed. This is common
    for tests that require external services.

    To run locally (with your .env loaded):
        OPENAI_API_KEY=sk-... pytest tests/ -v -k integration
    """

    def test_vector_store_add_and_search(self, sample_documents, tmp_path):
        """VectorStore should store docs and return results for a relevant query."""
        from src.retrieval.vector_store import VectorStore

        vs = VectorStore(
            persist_dir=str(tmp_path / "chromadb"),
            collection_name="test_collection"
        )

        # Convert to Chunk-like objects using a simple namespace
        class FakeChunk:
            def __init__(self, d):
                self.content = d["content"]
                self.metadata = d["metadata"]
                self.doc_id = d["metadata"]["doc_id"]
                self.source = d["metadata"]["source"]

        chunks = [FakeChunk(d) for d in sample_documents]
        vs.add_documents(chunks)

        results = vs.search("suspicious activity report deadline", top_k=2)
        assert len(results) > 0
        assert any("SAR" in r["content"] or "suspicious" in r["content"].lower()
                   for r in results)
