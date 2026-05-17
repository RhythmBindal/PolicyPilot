"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Hybrid Retriever (Dense + Sparse + RRF)                      ║
║  src/retrieval/hybrid.py                                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Hybrid Retrieval with Reciprocal Rank Fusion
───────────────────────────────────────────────────────
This is the most technically impressive part of the retrieval layer.
Knowing this in depth will impress any senior engineer in an interview.

THE PROBLEM WITH SINGLE-RETRIEVER SYSTEMS:
  Dense only: misses exact term matches ("clause 7(iii)", "SEBI/HO/2024/01")
  BM25 only: misses paraphrases ("RBI monetary policy" ≠ "central bank rate decision")

  Each retriever has a ranked list of results. We need to merge two ranked lists
  intelligently. Simple approaches:
    - Take the union and average scores → BAD: scores aren't on the same scale
    - Normalise scores and add → BETTER: but sensitive to outliers in each list

RECIPROCAL RANK FUSION (RRF):
  RRF (Cormack et al., 2009) is a simple, robust rank-merging algorithm
  that only looks at *rank position*, not actual scores. This makes it
  scale-invariant — it doesn't matter that BM25 scores are 0-30 and
  cosine similarity is 0-1.

  Formula: RRF_score(doc) = Σ_retriever [ 1 / (k + rank_in_that_retriever) ]

  Where k = 60 (a constant that dampens the contribution of low-ranked results).

  Example:
    Dense results:  [A(rank 1), B(rank 2), C(rank 3), D(rank 4)]
    BM25 results:   [C(rank 1), A(rank 2), E(rank 3), B(rank 4)]

    RRF scores:
      A: 1/(60+1) + 1/(60+2) = 0.01639 + 0.01613 = 0.03252  ← appears in both, near top
      C: 1/(60+3) + 1/(60+1) = 0.01587 + 0.01639 = 0.03226
      B: 1/(60+2) + 1/(60+4) = 0.01613 + 0.01563 = 0.03175
      D: 1/(60+4) = 0.01563  ← only in dense
      E: 1/(60+3) = 0.01587  ← only in BM25

    Final ranking: A → C → B → E → D

  NOTICE: A appears at rank 1 in dense and rank 2 in BM25, so it wins overall.
  C appears at rank 3 in dense but rank 1 in BM25, making it second.

  The elegance: documents that appear in BOTH retrievers get double contribution.
  Documents unique to one retriever still appear but ranked lower.

INTERVIEW ANSWER:
  "We used Reciprocal Rank Fusion to merge dense and sparse results because RRF
  is rank-position based, not score-magnitude based, making it robust to the
  different scoring scales of cosine similarity and BM25. Documents appearing
  in both retrievers get a natural boost, which in practice significantly
  improves answer faithfulness on exact-term queries like clause numbers."
"""

import logging
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines dense (ChromaDB) and sparse (BM25) retrieval using RRF.
    """

    RRF_K = 60  # Standard RRF constant — rarely needs tuning

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        dense_weight: float = 0.6,   # How much to trust dense results
        sparse_weight: float = 0.4,  # How much to trust BM25 results
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

        # Note on weights: We weight dense slightly higher because for
        # regulatory *understanding* queries, semantic meaning matters more.
        # For exact lookup queries, users tend to include specific terms anyway.

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Run both retrievers and fuse results with RRF.

        Returns top_k results, each with a fused_score and source info.
        """
        fetch_k = top_k * 3   # Fetch 3x from each, then re-rank and trim

        # Run both retrievers in parallel (in production you'd use asyncio)
        dense_results = self.vector_store.search(query, top_k=fetch_k)
        sparse_results = self.bm25_store.search(query, top_k=fetch_k)

        logger.debug(f"Dense: {len(dense_results)} results, Sparse: {len(sparse_results)} results")

        # Fuse using RRF
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)

        # Return top_k after fusion
        return fused[:top_k]

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict]
    ) -> list[dict]:
        """
        Merge two ranked lists using Reciprocal Rank Fusion.
        """
        # Score accumulator: chunk_id → running RRF score
        scores: dict[str, float] = {}
        # Store the actual document data by ID
        docs_by_id: dict[str, dict] = {}

        def get_id(result: dict) -> str:
            """Use chunk_id if available, otherwise use content hash."""
            meta = result.get("metadata", {})
            return meta.get("chunk_id") or str(hash(result["content"][:100]))

        # Process dense results
        for rank, result in enumerate(dense_results, start=1):
            doc_id = get_id(result)
            rrf_contribution = self.dense_weight / (self.RRF_K + rank)
            scores[doc_id] = scores.get(doc_id, 0) + rrf_contribution
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = result

        # Process sparse results
        for rank, result in enumerate(sparse_results, start=1):
            doc_id = get_id(result)
            rrf_contribution = self.sparse_weight / (self.RRF_K + rank)
            scores[doc_id] = scores.get(doc_id, 0) + rrf_contribution
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = result

        # Sort by fused score descending
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Build final result list
        fused_results = []
        for doc_id in sorted_ids:
            doc = docs_by_id[doc_id].copy()
            doc["fused_score"] = round(scores[doc_id], 6)
            doc["retriever"] = "hybrid"
            fused_results.append(doc)

        return fused_results
