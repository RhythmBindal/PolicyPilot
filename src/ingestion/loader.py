"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Document Loader                                              ║
║  src/ingestion/loader.py                                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Document Ingestion Pipeline
─────────────────────────────────────
Before any AI can "understand" a document, the document needs to be converted
from binary (PDF bytes) into clean text that the LLM can process.

The pipeline looks like:
    PDF file → Extract raw text → Clean noise → Produce Document objects

WHY THIS MATTERS FOR INTERVIEWS:
  "How did you handle document ingestion?" is a common RAG interview question.
  Key points to mention:
    1. PDFs are lossy — tables, headers, footers all need special handling
    2. pdfplumber > PyPDF2 for layout-aware text extraction
    3. You should preserve metadata (page numbers, source filename) for citation
    4. You version documents (v1, v2 of a policy) for change detection
"""

import os
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import pdfplumber

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """
    A Document is the fundamental unit that flows through our entire pipeline.

    INTERVIEW CONCEPT — Why store metadata?
    ────────────────────────────────────────
    When an agent retrieves a chunk and generates an answer, we need to be
    able to say "this answer came from page 4 of RBI_Circular_2024.pdf".
    Without metadata, you have an answer with no citation — useless in
    compliance contexts where auditability is everything.

    The doc_id is an MD5 hash of the filename — this lets us detect
    if the same document has been ingested before (idempotency).
    """
    content: str                          # The actual text
    source: str                           # Filename or path
    page_number: int = 0                  # Which page this came from
    doc_id: str = ""                      # Unique hash-based ID
    version: str = "v1"                   # For change detection (v1, v2, etc.)
    metadata: dict = field(default_factory=dict)  # Any extra info

    def __post_init__(self):
        # Auto-generate doc_id from source if not provided
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.source.encode()).hexdigest()[:12]


class PDFLoader:
    """
    Loads PDF files and extracts text page-by-page.

    INTERVIEW CONCEPT — Why pdfplumber over PyPDF2?
    ─────────────────────────────────────────────────
    PyPDF2 does basic text extraction but loses layout information.
    pdfplumber uses a coordinate-based approach — it knows where each
    word sits on the page. This matters for:
      - Tables: pdfplumber can extract them as structured data
      - Multi-column layouts: it doesn't merge columns incorrectly
      - Headers/footers: we can filter by Y-coordinate

    For regulatory documents (RBI circulars, SEBI notifications), which
    often have complex formatting, this difference is critical.
    """

    def __init__(self, version: str = "v1"):
        self.version = version

    def load(self, file_path: str) -> list[Document]:
        """
        Load a single PDF and return a list of Documents (one per page).

        We keep pages separate rather than concatenating everything — this
        preserves the page metadata we need for citations.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {file_path}")

        documents = []
        filename = path.name

        logger.info(f"Loading PDF: {filename}")

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # Extract text — pdfplumber returns None for image-only pages
                raw_text = page.extract_text()

                if not raw_text or raw_text.strip() == "":
                    logger.debug(f"  Skipping empty page {page_num}")
                    continue

                # Clean the extracted text
                cleaned_text = self._clean_text(raw_text)

                if len(cleaned_text) < 50:
                    # Skip pages that are basically empty after cleaning
                    # (e.g., pages with only a page number)
                    continue

                doc = Document(
                    content=cleaned_text,
                    source=filename,
                    page_number=page_num,
                    version=self.version,
                    metadata={
                        "file_path": str(path.absolute()),
                        "total_pages": len(pdf.pages),
                        "page_number": page_num,
                        "version": self.version,
                    }
                )
                documents.append(doc)

        logger.info(f"  Loaded {len(documents)} pages from {filename}")
        return documents

    def load_directory(self, directory: str, version: str = "v1") -> list[Document]:
        """
        Load all PDFs in a directory.
        Used for batch ingestion of a regulatory document library.
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        all_documents = []
        pdf_files = list(dir_path.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return []

        logger.info(f"Found {len(pdf_files)} PDFs in {directory}")
        for pdf_file in sorted(pdf_files):
            try:
                docs = self.load(str(pdf_file))
                all_documents.extend(docs)
            except Exception as e:
                logger.error(f"Failed to load {pdf_file.name}: {e}")

        return all_documents

    def _clean_text(self, text: str) -> str:
        """
        Remove common PDF extraction noise.

        INTERVIEW CONCEPT — Why clean text matters:
        ────────────────────────────────────────────
        Raw PDF text often contains:
          - Excessive whitespace / line breaks
          - Ligature issues (ﬁ instead of fi)
          - Header/footer noise repeated on every page
          - Unicode artifacts from font encoding

        If you feed dirty text into your embeddings, similar concepts
        get different vector representations. Cleaning normalises the
        input and improves retrieval quality.
        """
        import re

        # Collapse multiple spaces/newlines into single space
        text = re.sub(r'\n+', '\n', text)
        text = re.sub(r' +', ' ', text)

        # Fix common PDF ligature issues
        ligatures = {
            'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬀ': 'ff',
            'ﬃ': 'ffi', 'ﬄ': 'ffl',
            '‘': "'", '’': "'",   # left/right single quotation marks
            '“': '"', '”': '"',   # left/right double quotation marks
        }
        for ligature, replacement in ligatures.items():
            text = text.replace(ligature, replacement)

        return text.strip()
