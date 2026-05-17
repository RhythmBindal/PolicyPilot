"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — BM25 Sparse Retriever                                        ║
║  src/retrieval/bm25_store.py                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: BM25 — The "Old School" Retrieval Algorithm That Still Wins
──────────────────────────────────────────────────────────────────────
BM25 (Best Match 25) is a keyword-based ranking algorithm from 1994.
It's still used by Elasticsearch, Solr, and Lucene as their default.

HOW BM25 SCORES A DOCUMENT:
  Given a query "repo rate increase" and a document, BM25 scores by:

  1. Term Frequency (TF): How often does "repo", "rate", "increase" appear?
     But with diminishing returns — a word appearing 10x isn't 10x better than 2x.
     This saturation is controlled by parameter k1 (default 1.5).

  2. Inverse Document Frequency (IDF): How rare is this term across ALL documents?
     "rate" appears in many docs → low IDF (not distinctive)
     "repo" appears in fewer docs → higher IDF (more distinctive)
     Rare terms that match get boosted.

  3. Document Length Normalisation: Short documents that match are ranked higher
     than long documents that match, proportionally. Parameter b (default 0.75)
     controls this. Prevents long documents from winning just by volume.

  Formula (simplified):
    BM25(q, d) = Σ IDF(qi) × [TF(qi,d) × (k1+1)] / [TF(qi,d) + k1 × (1 - b + b × |d|/avgdl)]

WHY BM25 STILL MATTERS IN 2025 (INTERVIEW GOLD):
  Semantic search (dense retrieval) is great for paraphrase and concept matching.
  But it fails for exact terms. Try this:
    Query: "Section 7(a)(iii) of the SEBI circular"
    Dense retrieval: "Section 7 covers investor rights and sub-clause iii..."
    BM25: EXACTLY finds the document mentioning "Section 7(a)(iii)"

  Regulatory documents are full of exact codes, clause numbers, defined terms,
  and acronyms. BM25 retrieves these precisely where semantic search struggles.
  This is why hybrid retrieval beats either approach alone.

INTERVIEW QUESTION: "When would you use BM25 vs embeddings?"
  BM25: exact terms, IDs, clause numbers, product names, acronyms
  Dense: paraphrases, conceptual similarity, multilingual
  Both: production systems (hybrid is almost always better)
"""

import logging
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Store:
    """
    In-memory BM25 index over document chunks.

    NOTE: Unlike ChromaDB, BM25 doesn't persist to disk automatically.
    We add pickle serialisation so we don't have to re-index on every restart.
    In production, you'd use Elasticsearch for this layer.
    """

    def __init__(self, index_path: str = "./data/processed/bm25_index.pkl"):
        self.index_path = Path(index_path)
        self.bm25: BM25Okapi | None = None
        self.documents: list[dict] = []   # Stores the raw text + metadata
        self.tokenized_corpus: list[list[str]] = []

    def build_index(self, documents: list[dict]) -> None:
        """
        Build a BM25 index from a list of document chunks.

        CONCEPT: Tokenization for BM25
        ────────────────────────────────
        BM25 operates on tokens (words), not embeddings.
        Our tokenizer:
          1. Lowercases (so "Rate" and "rate" match)
          2. Splits on whitespace
          3. Strips punctuation from word boundaries

        In production you'd add stopword removal and stemming/lemmatization
        (e.g., "rates" → "rate", "increasing" → "increas") to improve recall.
        But for regulatory docs, we're careful — "Act" vs "act" might matter.
        """
        if not documents:
            logger.warning("No documents provided to build BM25 index.")
            return

        self.documents = documents
        self.tokenized_corpus = [
            self._tokenize(doc["content"]) for doc in documents
        ]

        # BM25Okapi is the most common variant with the k1/b parameters described above
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=1.5,   # Term frequency saturation
            b=0.75    # Document length normalisation
        )

        logger.info(f"BM25 index built with {len(documents)} documents.")
        self._save_index()

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Score all documents against the query and return top_k results.

        IMPORTANT: BM25 scores are not bounded like cosine similarity.
        They depend on the corpus. We normalise to [0, 1] by dividing
        by the max score — this lets us combine with cosine similarity
        in the hybrid retriever.
        """
        if self.bm25 is None:
            if self.index_path.exists():
                self._load_index()
            else:
                raise RuntimeError("BM25 index not built. Call build_index() first.")

        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Get indices of top_k scores (numpy-style argsort)
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        max_score = scores[top_indices[0]] if scores[top_indices[0]] > 0 else 1.0

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue  # Skip documents with zero relevance
            results.append({
                "content": self.documents[idx]["content"],
                "score": float(scores[idx]) / max_score,  # Normalise to [0, 1]
                "metadata": self.documents[idx].get("metadata", {}),
                "retriever": "sparse"  # Tag for hybrid retriever
            })

        return results

    def _tokenize(self, text: str) -> list[str]:
        """
        Simple whitespace + lowercase tokenizer.
        """
        import re
        # Lowercase and split on non-alphanumeric characters
        tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())
        return tokens

    def _save_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump({
                "bm25": self.bm25,
                "documents": self.documents,
                "tokenized_corpus": self.tokenized_corpus
            }, f)
        logger.info(f"BM25 index saved to {self.index_path}")

    def _load_index(self) -> None:
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.documents = data["documents"]
        self.tokenized_corpus = data["tokenized_corpus"]
        logger.info(f"BM25 index loaded from {self.index_path} ({len(self.documents)} docs)")
