"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Text Chunker                                                 ║
║  src/ingestion/chunker.py                                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Chunking Strategy — The Most Underrated Part of RAG
─────────────────────────────────────────────────────────────
A "chunk" is the unit of text you store in your vector database and retrieve.

WHY YOU CAN'T JUST EMBED THE WHOLE DOCUMENT:
  1. Token limits: GPT-4 has a 128k context window, but embedding models
     typically max out at 8192 tokens. A 100-page regulatory document is
     ~75,000 tokens — it won't fit.

  2. Retrieval precision: If you embed a whole page, the embedding is an
     "average" of all concepts on that page. Specific questions get diluted
     answers. Smaller chunks = more precise semantic matching.

  3. LLM context: Even if it fit, sending 100 pages to the LLM is expensive
     and causes the "lost in the middle" problem — LLMs are worse at
     processing information from the middle of very long inputs.

THE CHUNKING TRADEOFF:
  - Too small (50 tokens): Chunks lose context. "The requirement states that..."
    means nothing without knowing what document or section this is from.
  - Too large (2000 tokens): Poor retrieval precision, expensive embeddings.
  - Sweet spot: 300–600 tokens with ~15% overlap.

OVERLAP:
  If a key sentence falls at the boundary between chunk 4 and chunk 5,
  pure chunking would split the idea. Overlap ensures boundary sentences
  appear in both chunks, so neither loses the context.

INTERVIEW ANSWER:
  "We used recursive character splitting with 500-token chunks and 50-token
  overlap. We chose this over fixed character splitting because it respects
  sentence and paragraph boundaries — important for legal text where a sentence
  split mid-clause changes meaning entirely."
"""

import logging
from typing import Callable
from src.ingestion.loader import Document

logger = logging.getLogger(__name__)


class RecursiveChunker:
    """
    Splits documents into overlapping chunks using a hierarchy of separators.

    CONCEPT: Recursive Character Text Splitting
    ────────────────────────────────────────────
    The "recursive" part means we try to split on natural boundaries first:
      1. Try splitting on paragraph breaks (\n\n)
      2. If chunks are still too big, split on newlines (\n)
      3. If still too big, split on sentence endings (. ! ?)
      4. Last resort: split on spaces (word boundaries)
      5. Absolute last resort: split on characters

    This preserves semantic coherence much better than fixed-size character
    splitting, which might cut a sentence in half.
    """

    # The hierarchy of separators, from most to least preferred
    SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 500,       # Target size in tokens
        chunk_overlap: int = 50,     # How many tokens to repeat between chunks
        token_counter: Callable = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # If no token counter provided, use character count / 4 as approximation
        # (1 token ≈ 4 characters in English)
        self._count_tokens = token_counter or (lambda text: len(text) // 4)

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Chunk a list of Documents. Returns a new (larger) list of Documents
        where each Document is one chunk.

        We preserve and extend the metadata so every chunk knows exactly
        which document, page, and chunk index it came from.
        """
        all_chunks = []

        for doc in documents:
            chunks = self._split_text(doc.content)
            for i, chunk_text in enumerate(chunks):
                chunk_doc = Document(
                    content=chunk_text,
                    source=doc.source,
                    page_number=doc.page_number,
                    doc_id=doc.doc_id,
                    version=doc.version,
                    metadata={
                        **doc.metadata,                   # Inherit parent metadata
                        "chunk_index": i,                 # Which chunk within the page
                        "total_chunks_in_page": len(chunks),
                        "chunk_id": f"{doc.doc_id}_p{doc.page_number}_c{i}",
                    }
                )
                all_chunks.append(chunk_doc)

        logger.info(
            f"Chunked {len(documents)} pages → {len(all_chunks)} chunks "
            f"(avg {len(all_chunks)//max(len(documents),1)} chunks/page)"
        )
        return all_chunks

    def _split_text(self, text: str) -> list[str]:
        """
        Core recursive splitting logic.

        INTERVIEW DEEP DIVE — How overlap works:
        ─────────────────────────────────────────
        Suppose we have tokens [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        with chunk_size=4 and overlap=2:

          Chunk 1: [1, 2, 3, 4]
          Chunk 2: [3, 4, 5, 6]   ← starts 2 tokens before end of chunk 1
          Chunk 3: [5, 6, 7, 8]
          Chunk 4: [7, 8, 9, 10]

        This ensures that any idea spanning the boundary between chunks
        4 and 5 is fully represented in at least one chunk.
        """
        if self._count_tokens(text) <= self.chunk_size:
            return [text] if text.strip() else []

        # Find the best separator to use at this level
        for separator in self.SEPARATORS:
            if separator == "":
                # Absolute fallback: hard character split
                return self._hard_split(text)

            if separator in text:
                splits = text.split(separator)
                return self._merge_splits(splits, separator)

        return [text]

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        """
        After splitting on a separator, re-merge small pieces into
        chunks that approach (but don't exceed) chunk_size.
        """
        chunks = []
        current_chunk_parts = []
        current_size = 0

        for split in splits:
            split_size = self._count_tokens(split)

            if current_size + split_size > self.chunk_size and current_chunk_parts:
                # Current chunk is full — flush it
                chunk_text = separator.join(current_chunk_parts)
                if chunk_text.strip():
                    chunks.append(chunk_text.strip())

                # Start new chunk WITH overlap from the end of the current chunk
                overlap_parts = self._get_overlap_parts(
                    current_chunk_parts, separator
                )
                current_chunk_parts = overlap_parts
                current_size = self._count_tokens(separator.join(overlap_parts))

            current_chunk_parts.append(split)
            current_size += split_size

        # Flush remaining
        if current_chunk_parts:
            chunk_text = separator.join(current_chunk_parts)
            if chunk_text.strip():
                chunks.append(chunk_text.strip())

        return chunks

    def _get_overlap_parts(self, parts: list[str], separator: str) -> list[str]:
        """
        Return the last N tokens worth of parts for the overlap window.
        """
        overlap_parts = []
        overlap_size = 0

        for part in reversed(parts):
            part_size = self._count_tokens(part)
            if overlap_size + part_size > self.chunk_overlap:
                break
            overlap_parts.insert(0, part)
            overlap_size += part_size

        return overlap_parts

    def _hard_split(self, text: str) -> list[str]:
        """
        Last resort: split by raw character count (approximated as tokens * 4).
        Preserves overlap.
        """
        char_size = self.chunk_size * 4
        char_overlap = self.chunk_overlap * 4
        chunks = []
        start = 0

        while start < len(text):
            end = start + char_size
            chunks.append(text[start:end].strip())
            start = end - char_overlap  # Overlap by going back

        return [c for c in chunks if c]
