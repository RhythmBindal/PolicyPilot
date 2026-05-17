"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — LangGraph State Definition                                   ║
║  src/agents/state.py                                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

CONCEPT: LangGraph State — The Backbone of Multi-Agent Systems
───────────────────────────────────────────────────────────────
LangGraph is built around a single core idea: the STATE.

In a traditional LangChain chain, data flows through sequentially.
In LangGraph, ALL agents share a single typed state object that gets
passed between nodes. Each agent READS from the state and WRITES back to it.

WHY THIS MATTERS:
  Think of the state like a shared whiteboard in a team meeting.
  - The Retriever writes the documents it found
  - The Cross-Referencer reads those documents and writes its analysis
  - The Change Detector reads the documents and writes version diffs
  - The Report Writer reads EVERYTHING and writes the final report

  Without a shared state, each agent would need to be given all context
  explicitly. With state, agents are decoupled — the orchestrator decides
  what runs when, not how data passes.

TYPESCRIPT PARALLEL (if they ask in interviews):
  LangGraph state is like Redux state in React — a central store that
  all components (agents) read from and dispatch updates to.
  The graph itself is like the Redux reducer — it manages transitions.

INTERVIEW QUESTION: "How do your agents communicate?"
  "All agents share a typed state dictionary defined with TypedDict.
  Each agent node receives the full state, performs its task, and returns
  a dict of only the fields it modified. LangGraph merges these updates
  back into the state using the Annotated reducers — for lists we use
  the add operator so results accumulate rather than overwrite."
"""

from typing import Annotated, TypedDict
from operator import add


class PolicyPilotState(TypedDict):
    """
    The shared state that flows through the entire PolicyPilot graph.

    Every field here is either:
      - An INPUT field (set at the start, read by agents)
      - An OUTPUT field (written by agents as they complete work)
      - A CONTROL field (used by the orchestrator for routing decisions)

    The Annotated[list, add] pattern tells LangGraph:
    "When this field is updated, ADD the new items to the existing list,
     don't replace it." This is how we accumulate results from multiple
     parallel agents.
    """

    # ── INPUT FIELDS ──────────────────────────────────────────────────────────
    query: str
    """The user's natural language question."""

    documents_v1_path: str
    """Path to the 'old' version of the document (for change detection)."""

    documents_v2_path: str
    """Path to the 'new' version of the document (for change detection)."""

    # ── RETRIEVAL OUTPUT ──────────────────────────────────────────────────────
    retrieved_chunks: Annotated[list[dict], add]
    """
    Chunks returned by the hybrid retriever.
    Each dict has: content, score, metadata (source, page, chunk_id).
    Using Annotated[list, add] means agents can append to this list.
    """

    # ── AGENT OUTPUTS ─────────────────────────────────────────────────────────
    cross_reference_analysis: str
    """
    Output from the Cross-Referencer agent.
    Maps a clause in one document to related clauses in other documents.
    E.g., "Section 4(b) of RBI_2024 aligns with Section 2(a) of SEBI_2023,
    both requiring disclosure within 5 business days."
    """

    change_detection_report: str
    """
    Output from the Change-Detector agent.
    A structured diff of policy changes between v1 and v2 of a document.
    E.g., "Penalty amount changed from ₹5 lakh to ₹10 lakh in Section 6."
    """

    # ── FINAL OUTPUT ──────────────────────────────────────────────────────────
    final_report: str
    """
    The Report Writer agent's final output.
    A structured brief with: summary, key findings, citations, risk flags.
    """

    # ── CONTROL / METADATA ────────────────────────────────────────────────────
    error: str
    """Set by any agent if it encounters an unrecoverable error."""

    session_id: str
    """
    Unique ID for this query session.
    Used by the memory layer to store query history.
    """

    run_change_detection: bool
    """
    Whether to run the change detection agent.
    Only True when the user provides both v1 and v2 document paths.
    The orchestrator checks this field for conditional routing.
    """
