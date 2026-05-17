"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Cross-Referencer Agent                                       ║
║  src/agents/cross_referencer.py                                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Structured Outputs from LLMs
───────────────────────────────────────
This agent introduces an important production pattern: making LLMs return
STRUCTURED data instead of free-form text.

WHY STRUCTURED OUTPUTS:
  If you ask an LLM "analyse these documents" and it returns free text,
  the next agent has to parse that free text to extract information.
  This is fragile — any formatting variation breaks your pipeline.

  Instead, define a Pydantic model for the expected output, and use
  LangChain's `.with_structured_output()`. The LLM is forced to return
  a JSON object matching your schema. Every field is guaranteed to exist.

  This is the difference between:
    ❌ "The two documents both mention a 5-day disclosure window."
    ✅ CrossReferenceResult(
         clauses=[
           ClauseMatch(
             source_doc="RBI_2024.pdf",
             source_clause="Section 4(b)",
             matched_doc="SEBI_2023.pdf",
             matched_clause="Section 2(a)",
             relationship="identical_requirement",
             summary="Both require disclosure within 5 business days"
           )
         ]
       )

INTERVIEW CONCEPT — Tool Use vs Structured Output:
  Tool use: LLM decides when to call an external function (database, API)
  Structured output: LLM is forced to return a specific JSON schema

  They solve different problems:
  - Tool use: "Should I search the web? Let me decide..."
  - Structured output: "I must return a CrossReferenceResult"

  In our agents, we use structured output for all analytical tasks
  because we need downstream agents to reliably parse the results.
"""

import logging
import os
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.agents.state import PolicyPilotState

logger = logging.getLogger(__name__)


# ── Structured Output Schema ────────────────────────────────────────────────

class ClauseMatch(BaseModel):
    """A single cross-reference match between two regulatory clauses."""
    source_doc: str = Field(description="Filename of the primary document")
    source_clause: str = Field(description="Section/clause identifier in source doc")
    matched_doc: str = Field(description="Filename of the matched document")
    matched_clause: str = Field(description="Section/clause identifier in matched doc")
    relationship: str = Field(
        description="One of: identical_requirement | conflicting_requirement | complementary | supersedes"
    )
    summary: str = Field(description="One-sentence summary of how these clauses relate")


class CrossReferenceResult(BaseModel):
    """The full output from the Cross-Referencer agent."""
    matches: list[ClauseMatch] = Field(
        description="List of cross-reference matches found",
        default_factory=list
    )
    conflicts: list[str] = Field(
        description="List of direct conflicts found between documents",
        default_factory=list
    )
    synthesis: str = Field(
        description="2-3 sentence synthesis of how the retrieved documents interrelate on the query topic"
    )


CROSS_REFERENCE_PROMPT = ChatPromptTemplate.from_template("""
You are a regulatory compliance analyst specialising in cross-document analysis.

USER QUERY: {query}

RETRIEVED DOCUMENT CHUNKS:
{chunks_text}

Your task:
1. Identify where different documents reference the same regulatory requirement
2. Flag any CONFLICTS where documents contradict each other
3. Map clause numbers/section identifiers explicitly
4. Provide a synthesis of how the documents collectively address the query

Be precise about clause identifiers. If a document doesn't explicitly number clauses, describe the section (e.g., "paragraph 3 under 'Reporting Requirements'").
""")


def cross_referencer_agent(state: PolicyPilotState) -> dict:
    """
    LangGraph node: find cross-document relationships in retrieved chunks.

    Takes the retrieved_chunks from state, runs structured LLM analysis,
    and writes the cross_reference_analysis back to state.
    """
    chunks = state.get("retrieved_chunks", [])
    query = state["query"]

    if not chunks:
        logger.warning("[CrossReferencer] No chunks to analyse.")
        return {"cross_reference_analysis": "No relevant document chunks were retrieved."}

    logger.info(f"[CrossReferencer] Analysing {len(chunks)} chunks across sources...")

    # Format chunks for the prompt — include source info for citation
    chunks_text = _format_chunks_for_prompt(chunks)

    llm = ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"),
        temperature=0
    )

    # with_structured_output forces the LLM to return a valid CrossReferenceResult
    structured_llm = llm.with_structured_output(CrossReferenceResult)
    chain = CROSS_REFERENCE_PROMPT | structured_llm

    try:
        result: CrossReferenceResult = chain.invoke({
            "query": query,
            "chunks_text": chunks_text
        })

        # Format as a readable string for the Report Writer
        analysis = _format_cross_reference_result(result)
        logger.info(f"[CrossReferencer] Found {len(result.matches)} clause matches, "
                    f"{len(result.conflicts)} conflicts")
        return {"cross_reference_analysis": analysis}

    except Exception as e:
        logger.error(f"[CrossReferencer] Error: {e}")
        return {"cross_reference_analysis": f"Cross-reference analysis failed: {str(e)}"}


def _format_chunks_for_prompt(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable block for the LLM prompt."""
    lines = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("source", "Unknown")
        page = meta.get("page_number", "?")
        lines.append(f"[CHUNK {i}] Source: {source}, Page: {page}")
        lines.append(chunk["content"])
        lines.append("---")
    return "\n".join(lines)


def _format_cross_reference_result(result: CrossReferenceResult) -> str:
    """Convert structured output to human-readable markdown."""
    lines = ["## Cross-Reference Analysis\n"]

    if result.matches:
        lines.append("### Clause Matches Found")
        for m in result.matches:
            lines.append(
                f"- **{m.source_doc}** ({m.source_clause}) ↔ "
                f"**{m.matched_doc}** ({m.matched_clause})\n"
                f"  Relationship: `{m.relationship}` — {m.summary}"
            )

    if result.conflicts:
        lines.append("\n### ⚠️ Conflicts Detected")
        for conflict in result.conflicts:
            lines.append(f"- {conflict}")

    lines.append(f"\n### Synthesis\n{result.synthesis}")

    return "\n".join(lines)
