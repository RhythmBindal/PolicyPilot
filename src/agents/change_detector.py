"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Change Detector Agent                                        ║
║  src/agents/change_detector.py                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: Semantic Diffing — The Differentiator Nobody Else Builds
──────────────────────────────────────────────────────────────────
This is the agent that makes PolicyPilot stand out from every other RAG project.

WHAT IS SEMANTIC DIFFING?
  Traditional text diff (like `git diff`): finds TEXTUAL differences.
    "The penalty is ₹5 lakh" vs "The penalty is ₹10 lakh"
    → diff: -₹5 lakh +₹10 lakh ✓

  But what about this?
    v1: "The reporting entity must file a SAR within 7 days"
    v2: "STR shall be submitted by the obligated institution no later than one week"

  A textual diff says these are completely different sentences.
  A semantic diff recognises they express the same requirement — the
  CONTENT is the same, only the LANGUAGE changed. This is crucial for
  compliance teams who need to know: "did the actual RULE change, or just
  the wording?"

HOW WE IMPLEMENT SEMANTIC DIFFING:
  1. Embed all chunks of v1 document → vector space
  2. Embed all chunks of v2 document → vector space
  3. For each chunk in v2, find its nearest neighbour in v1
  4. If similarity > threshold (0.92): semantically identical (wording changed)
  5. If similarity 0.70-0.92: semantically similar (minor content change)
  6. If similarity < 0.70: new content with no v1 equivalent
  7. v1 chunks with no close v2 match: deleted/removed requirements

  Then pass the flagged changes to the LLM for interpretation:
  "These 3 chunks changed significantly. What do the changes MEAN for compliance?"

INTERVIEW STORY:
  "At JPMC we faced exactly this problem with annual SWIFT upgrades — a 400-page
  spec update where 90% was cosmetic rewording. Our change detector reduced the
  human review burden by flagging only the 12 chunks where the actual rules
  changed. That's the kind of time-saving that enterprise compliance teams care about."
"""

import logging
import os
import numpy as np
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.agents.state import PolicyPilotState
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Thresholds for semantic similarity interpretation
IDENTICAL_THRESHOLD = 0.92    # Essentially same content, wording changed
SIMILAR_THRESHOLD = 0.70      # Related but meaningfully different
# Below SIMILAR_THRESHOLD = new/deleted content


class PolicyChange(BaseModel):
    """Represents a single detected change between policy versions."""
    change_type: str = Field(
        description="One of: AMENDED | ADDED | REMOVED | RESTRUCTURED | UNCHANGED"
    )
    section: str = Field(description="Section or topic of the change")
    v1_summary: str = Field(description="What v1 said (brief)")
    v2_summary: str = Field(description="What v2 says (brief)")
    compliance_impact: str = Field(
        description="HIGH | MEDIUM | LOW — impact on compliance obligations"
    )
    action_required: str = Field(
        description="What a compliance team needs to do in response to this change"
    )


class ChangeDetectionReport(BaseModel):
    """Full structured report from the Change Detector."""
    changes: list[PolicyChange] = Field(default_factory=list)
    unchanged_percentage: float = Field(
        description="Estimated percentage of document that is semantically unchanged"
    )
    executive_summary: str = Field(
        description="2-3 sentence executive summary of what changed and its significance"
    )


CHANGE_ANALYSIS_PROMPT = ChatPromptTemplate.from_template("""
You are a regulatory compliance analyst comparing two versions of a policy document.

QUERY CONTEXT: {query}

DETECTED SEMANTIC CHANGES:
{changes_text}

For each changed section:
1. Classify the change type (AMENDED / ADDED / REMOVED / RESTRUCTURED)
2. Summarise what the old version said vs what the new version says
3. Assess compliance impact (HIGH = new obligation or penalty; MEDIUM = clarification; LOW = cosmetic)
4. State what action the compliance team should take

Focus only on substantive changes. Ignore pure formatting/wording changes where the meaning is preserved.
""")


def change_detector_agent(
    state: PolicyPilotState,
    vector_store: VectorStore
) -> dict:
    """
    LangGraph node: detect semantic changes between v1 and v2 of a policy document.

    Only runs when state['run_change_detection'] is True.
    """
    if not state.get("run_change_detection"):
        logger.info("[ChangeDetector] Skipping — no v1/v2 documents provided.")
        return {"change_detection_report": ""}

    v1_source = state.get("documents_v1_path", "")
    v2_source = state.get("documents_v2_path", "")

    if not v1_source or not v2_source:
        return {"change_detection_report": "Change detection requires both v1 and v2 document paths."}

    logger.info(f"[ChangeDetector] Comparing {v1_source} (v1) vs {v2_source} (v2)")

    # Retrieve all chunks for each version from the vector store
    v1_chunks = vector_store.get_by_source(v1_source)
    v2_chunks = vector_store.get_by_source(v2_source)

    if not v1_chunks or not v2_chunks:
        return {"change_detection_report": "Could not retrieve document chunks for comparison."}

    logger.info(f"[ChangeDetector] v1: {len(v1_chunks)} chunks, v2: {len(v2_chunks)} chunks")

    # Get embeddings using the vector_store's local sentence-transformers model.
    # This reuses the same model used at ingestion time — critical for consistent
    # vector spaces. We call _embed_texts() which returns raw float vectors.
    v1_embeddings = np.array(vector_store._embed_texts([c["content"] for c in v1_chunks]))
    v2_embeddings = np.array(vector_store._embed_texts([c["content"] for c in v2_chunks]))

    # Semantic diff: find changes
    changed_pairs, added_chunks, removed_chunks = _semantic_diff(
        v1_chunks, v1_embeddings,
        v2_chunks, v2_embeddings
    )

    # Build text description of changes for the LLM
    changes_text = _format_changes_for_llm(changed_pairs, added_chunks, removed_chunks)

    total_chunks = len(v2_chunks)
    changed_count = len(changed_pairs) + len(added_chunks) + len(removed_chunks)
    unchanged_pct = round((1 - changed_count / max(total_chunks, 1)) * 100, 1)

    # LLM interprets the changes using Claude Haiku
    llm = ChatGoogleGenerativeAI(model=os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"), temperature=0)
    structured_llm = llm.with_structured_output(ChangeDetectionReport)
    chain = CHANGE_ANALYSIS_PROMPT | structured_llm

    try:
        result: ChangeDetectionReport = chain.invoke({
            "query": state.get("query", ""),
            "changes_text": changes_text
        })
        result.unchanged_percentage = unchanged_pct

        report = _format_change_report(result)
        logger.info(
            f"[ChangeDetector] {len(result.changes)} changes found, "
            f"{unchanged_pct}% unchanged"
        )
        return {"change_detection_report": report}

    except Exception as e:
        logger.error(f"[ChangeDetector] Error: {e}")
        return {"change_detection_report": f"Change detection failed: {str(e)}"}


def _semantic_diff(
    v1_chunks, v1_embs,
    v2_chunks, v2_embs
) -> tuple[list, list, list]:
    """
    Core semantic diffing logic using cosine similarity.

    Returns:
      changed_pairs: [(v1_chunk, v2_chunk, similarity_score), ...]
      added_chunks: [v2_chunk, ...]  — no close v1 match
      removed_chunks: [v1_chunk, ...] — no close v2 match
    """
    # Cosine similarity matrix: (n_v2, n_v1)
    # similarity[i][j] = similarity between v2_chunk[i] and v1_chunk[j]
    v1_norm = v1_embs / np.linalg.norm(v1_embs, axis=1, keepdims=True)
    v2_norm = v2_embs / np.linalg.norm(v2_embs, axis=1, keepdims=True)
    similarity_matrix = v2_norm @ v1_norm.T

    changed_pairs = []
    added_chunks = []
    matched_v1_indices = set()

    for i, v2_chunk in enumerate(v2_chunks):
        best_v1_idx = np.argmax(similarity_matrix[i])
        best_similarity = similarity_matrix[i][best_v1_idx]

        if best_similarity >= IDENTICAL_THRESHOLD:
            # Semantically identical — skip (unchanged)
            matched_v1_indices.add(best_v1_idx)

        elif best_similarity >= SIMILAR_THRESHOLD:
            # Meaningfully changed
            changed_pairs.append((
                v1_chunks[best_v1_idx],
                v2_chunk,
                float(best_similarity)
            ))
            matched_v1_indices.add(best_v1_idx)

        else:
            # New content in v2 with no v1 equivalent
            added_chunks.append(v2_chunk)

    # v1 chunks with no v2 match = removed content
    removed_chunks = [
        v1_chunks[j] for j in range(len(v1_chunks))
        if j not in matched_v1_indices
    ]

    return changed_pairs, added_chunks, removed_chunks


def _format_changes_for_llm(changed_pairs, added_chunks, removed_chunks) -> str:
    lines = []
    for v1, v2, sim in changed_pairs[:10]:  # Cap at 10 for context length
        lines.append(f"[AMENDED] Similarity: {sim:.2f}")
        lines.append(f"  OLD: {v1['content'][:300]}")
        lines.append(f"  NEW: {v2['content'][:300]}")
        lines.append("")
    for chunk in added_chunks[:5]:
        lines.append(f"[ADDED] {chunk['content'][:300]}")
        lines.append("")
    for chunk in removed_chunks[:5]:
        lines.append(f"[REMOVED] {chunk['content'][:300]}")
        lines.append("")
    return "\n".join(lines) or "No significant semantic changes detected."


def _format_change_report(result: ChangeDetectionReport) -> str:
    lines = [
        "## Policy Change Detection Report\n",
        f"**Unchanged Content:** ~{result.unchanged_percentage}%\n",
        f"### Executive Summary\n{result.executive_summary}\n",
        "### Changes Requiring Action\n"
    ]
    for c in result.changes:
        impact_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(c.compliance_impact, "⚪")
        lines.append(
            f"**{impact_emoji} {c.change_type}: {c.section}**\n"
            f"- Was: {c.v1_summary}\n"
            f"- Now: {c.v2_summary}\n"
            f"- Action: {c.action_required}\n"
        )
    return "\n".join(lines)
