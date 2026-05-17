"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Retriever Agent                                              ║
║  src/agents/retriever_agent.py                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: What Is an Agent Node in LangGraph?
─────────────────────────────────────────────
In LangGraph, an "agent" is just a Python function with this signature:
    def my_agent(state: YourState) -> dict

  - It receives the FULL current state
  - It does its work (call LLM, search DB, run calculations)
  - It returns a PARTIAL state update (only the fields it changed)
  - LangGraph merges this update into the state and moves to the next node

The Retriever Agent's job is ONLY to find relevant document chunks.
It doesn't reason, summarise, or answer. That's separation of concerns.

WHY SEPARATE RETRIEVAL FROM REASONING?
  In a monolithic RAG chain, one LLM call does retrieval AND answering.
  This breaks for complex regulatory queries because:
  1. The LLM might retrieve broadly but then use only one source
  2. No visibility into what was retrieved (debugging nightmare)
  3. Can't swap retrieval strategy without rewriting the whole chain

  With a separate Retriever Agent:
  - You can inspect exactly what it retrieved (observability)
  - You can A/B test retrieval strategies without touching answer generation
  - The next agents can see the retrieved chunks and decide what's relevant

QUERY EXPANSION (advanced technique used here):
  Simple RAG: embed the query exactly as the user typed it.
  Problem: "What are the penalties for late submission?" might not match
           chunks that say "Non-compliance fee for overdue filings: ₹10,000"

  Solution: Use an LLM to expand the query into 3 variants before searching:
    Original: "penalties for late submission"
    Expanded 1: "fines for overdue regulatory filings"
    Expanded 2: "non-compliance charges delayed reports"
    Expanded 3: "monetary consequences of missing deadlines"

  Search with all 4, fuse with RRF. This dramatically improves recall.
  This is called "HyDE" (Hypothetical Document Embedding) or "query expansion."
"""

import logging
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.agents.state import PolicyPilotState
from src.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

# Prompt to expand the user's query into multiple search variants
QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_template("""
You are a regulatory document search specialist.
Given a user's query, generate 3 alternative search queries that would help
find relevant information in regulatory and compliance documents.

The alternatives should:
- Use different phrasing but same intent
- Include regulatory/legal terminology variants
- Be concise (under 15 words each)

User query: {query}

Return ONLY 3 numbered alternatives, one per line. No explanation.
""")


def retriever_agent(state: PolicyPilotState, retriever: HybridRetriever) -> dict:
    """
    LangGraph node: retrieve relevant document chunks using hybrid search.

    FLOW:
    1. Expand the query into 3 variants using an LLM
    2. Run hybrid retrieval for each variant
    3. Fuse all results with RRF (deduplicating by chunk_id)
    4. Return top chunks to the state
    """
    query = state["query"]
    logger.info(f"[RetrieverAgent] Query: {query[:80]}...")

    llm = ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"),
        temperature=0   # Deterministic for retrieval tasks
    )

    # Step 1: Expand the query
    try:
        chain = QUERY_EXPANSION_PROMPT | llm
        expansion_response = chain.invoke({"query": query})
        expanded_queries = _parse_expansions(expansion_response.content)
        logger.info(f"[RetrieverAgent] Expanded to {len(expanded_queries)} queries")
    except Exception as e:
        logger.warning(f"[RetrieverAgent] Query expansion failed: {e}. Using original.")
        expanded_queries = []

    all_queries = [query] + expanded_queries

    # Step 2: Retrieve for each query variant
    seen_ids = set()
    all_chunks = []

    for q in all_queries:
        results = retriever.retrieve(q, top_k=5)
        for result in results:
            chunk_id = result.get("metadata", {}).get("chunk_id", result["content"][:50])
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(result)

    # Step 3: Sort by fused_score and take top 10
    all_chunks.sort(key=lambda x: x.get("fused_score", x.get("score", 0)), reverse=True)
    top_chunks = all_chunks[:10]

    logger.info(f"[RetrieverAgent] Retrieved {len(top_chunks)} unique chunks")

    # Return state update — ONLY the field this agent modifies
    return {"retrieved_chunks": top_chunks}


def _parse_expansions(response_text: str) -> list[str]:
    """Parse the LLM's numbered list of query expansions."""
    lines = response_text.strip().split("\n")
    queries = []
    for line in lines:
        # Remove numbering like "1. " or "1) "
        clean = line.strip()
        if clean and clean[0].isdigit():
            clean = clean.split(".", 1)[-1].strip()
            clean = clean.split(")", 1)[-1].strip()
        if clean and len(clean) > 5:
            queries.append(clean)
    return queries[:3]  # Max 3 expansions
