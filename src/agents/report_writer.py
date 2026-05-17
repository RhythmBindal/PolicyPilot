"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Report Writer Agent                                          ║
║  src/agents/report_writer.py                                                ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: The Synthesis Agent — Reading Everything, Writing One Brief
──────────────────────────────────────────────────────────────────────
The Report Writer is the final agent. It receives ALL prior agent outputs:
  - retrieved_chunks (the raw evidence)
  - cross_reference_analysis (how documents interrelate)
  - change_detection_report (what changed, if applicable)

Its job: synthesise everything into one structured, actionable brief
that a compliance professional can act on immediately.

CONCEPT: Grounding vs. Hallucination
───────────────────────────────────────
In RAG, "grounding" means anchoring every claim to a retrieved source.
The Report Writer is instructed to ONLY use information from the retrieved
chunks — never its training knowledge. This is critical for regulatory AI:
if the LLM says "the SEBI deadline is 7 days" from training data but the
actual retrieved circular says "5 days", you have a compliance failure.

We enforce grounding by:
  1. Telling the LLM explicitly in the prompt: cite sources for every claim
  2. Asking for a "confidence" field — if the LLM isn't sure, it says so
  3. Providing citations as (Source: document.pdf, Page: 4) format

INTERVIEW CONCEPT — Chain-of-Thought vs Direct Answer:
  For complex reasoning tasks, asking the LLM to "think step by step"
  before answering improves accuracy significantly (Wei et al., 2022).
  We ask the Report Writer to structure its reasoning as:
    1. What did the retrieval find?
    2. What do the cross-references tell us?
    3. Are there any changes or conflicts to flag?
    4. What is the answer to the user's query?
  Only then does it write the final brief.
"""

import logging
import os
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.agents.state import PolicyPilotState

logger = logging.getLogger(__name__)


class Citation(BaseModel):
    source: str
    page: int
    quote: str = Field(description="Brief direct quote supporting the claim")


class PolicyBrief(BaseModel):
    """The final structured output delivered to the user."""
    executive_summary: str = Field(
        description="2-3 sentence direct answer to the user's query"
    )
    key_findings: list[str] = Field(
        description="3-5 specific findings, each grounded in a retrieved source"
    )
    citations: list[Citation] = Field(
        description="Sources used, with page numbers and supporting quotes"
    )
    risk_flags: list[str] = Field(
        description="Any compliance risks, conflicts, or ambiguities found",
        default_factory=list
    )
    confidence: str = Field(
        description="HIGH | MEDIUM | LOW — how confident the system is in this answer"
    )
    confidence_reason: str = Field(
        description="Why this confidence level was assigned"
    )


REPORT_WRITER_PROMPT = ChatPromptTemplate.from_template("""
You are a senior regulatory compliance analyst writing a policy intelligence brief.

USER QUERY: {query}

RETRIEVED EVIDENCE:
{chunks_text}

CROSS-REFERENCE ANALYSIS:
{cross_reference_analysis}

CHANGE DETECTION REPORT:
{change_detection_report}

INSTRUCTIONS:
1. Answer the user's query DIRECTLY and PRECISELY in the executive summary
2. Ground every claim in the retrieved evidence — cite (Source: filename, Page: X)
3. Flag any conflicts, ambiguities, or gaps in the retrieved documents
4. Assign confidence: HIGH if multiple sources agree, MEDIUM if one source, LOW if ambiguous
5. Do NOT use information from your training data — only what is in the retrieved evidence above

Write the brief now.
""")


def report_writer_agent(state: PolicyPilotState) -> dict:
    """
    LangGraph node: synthesise all agent outputs into a final policy brief.
    """
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])
    cross_ref = state.get("cross_reference_analysis", "Not performed.")
    change_report = state.get("change_detection_report", "Not applicable.")

    logger.info(f"[ReportWriter] Writing final brief for: {query[:60]}...")

    chunks_text = _format_chunks(chunks)

    llm = ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"),
        temperature=0
    )
    structured_llm = llm.with_structured_output(PolicyBrief)
    chain = REPORT_WRITER_PROMPT | structured_llm

    try:
        brief: PolicyBrief = chain.invoke({
            "query": query,
            "chunks_text": chunks_text,
            "cross_reference_analysis": cross_ref,
            "change_detection_report": change_report,
        })

        final_report = _format_brief(brief, query)
        logger.info(f"[ReportWriter] Brief written. Confidence: {brief.confidence}")
        return {"final_report": final_report}

    except Exception as e:
        logger.error(f"[ReportWriter] Error: {e}")
        return {"final_report": f"Report generation failed: {str(e)}"}


def _format_chunks(chunks: list[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks[:8], 1):  # Use top 8 for context length
        meta = c.get("metadata", {})
        lines.append(
            f"[{i}] {meta.get('source','?')} p.{meta.get('page_number','?')}: "
            f"{c['content'][:400]}"
        )
    return "\n\n".join(lines)


def _format_brief(brief: PolicyBrief, query: str) -> str:
    confidence_emoji = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(brief.confidence, "⚪")

    lines = [
        f"# Policy Intelligence Brief",
        f"**Query:** {query}\n",
        f"## Executive Summary",
        brief.executive_summary,
        f"\n## Key Findings",
    ]
    for i, finding in enumerate(brief.key_findings, 1):
        lines.append(f"{i}. {finding}")

    if brief.risk_flags:
        lines.append("\n## ⚠️ Risk Flags")
        for flag in brief.risk_flags:
            lines.append(f"- {flag}")

    lines.append("\n## Sources")
    for c in brief.citations:
        lines.append(f"- **{c.source}**, p.{c.page}: *\"{c.quote}\"*")

    lines.append(
        f"\n---\n{confidence_emoji} **Confidence: {brief.confidence}** — {brief.confidence_reason}"
    )
    return "\n".join(lines)
