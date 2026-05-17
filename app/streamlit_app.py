"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  PolicyPilot — Streamlit UI                                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
Run with: streamlit run app/streamlit_app.py
Make sure FastAPI is running first: uvicorn src.api.main:app --reload
"""

import streamlit as st
import httpx
import uuid

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="PolicyPilot",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ PolicyPilot")
st.caption("Multi-Agent Regulatory Intelligence System")

# ── Session State ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "history" not in st.session_state:
    st.session_state.history = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("📂 Ingest Documents")
    doc_dir = st.text_input("Document directory", value="./data/raw")
    doc_version = st.selectbox("Version label", ["v1", "v2", "v3"])
    if st.button("Ingest PDFs"):
        with st.spinner("Ingesting documents..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/ingest",
                    json={"directory": doc_dir, "version": doc_version},
                    timeout=120
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ {data['message']}")
                else:
                    st.error(f"Error: {resp.text}")
            except Exception as e:
                st.error(f"Connection error: {e}")

    st.divider()

    st.subheader("🔍 Change Detection (Optional)")
    v1_doc = st.text_input("Old document filename (v1)", placeholder="RBI_circular_2023.pdf")
    v2_doc = st.text_input("New document filename (v2)", placeholder="RBI_circular_2024.pdf")

    st.divider()

    # Health check
    try:
        health = httpx.get(f"{API_URL}/health", timeout=3)
        if health.status_code == 200:
            data = health.json()
            st.success(f"🟢 API Online | {data['vector_store_size']} chunks indexed")
        else:
            st.error("🔴 API Error")
    except Exception:
        st.warning("🟡 API Offline — start with: uvicorn src.api.main:app --reload")

# ── Main Query Interface ───────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    query = st.text_area(
        "Ask a regulatory question",
        placeholder="e.g. What are the disclosure requirements for related-party transactions under SEBI regulations?",
        height=100
    )

    if st.button("🔍 Analyse", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Running agents... (retriever → cross-ref → report writer)"):
                try:
                    payload = {
                        "query": query,
                        "session_id": st.session_state.session_id,
                        "v1_document": v1_doc,
                        "v2_document": v2_doc,
                    }
                    resp = httpx.post(f"{API_URL}/query", json=payload, timeout=120)

                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.history.append({
                            "query": query,
                            "report": data["final_report"],
                            "retrieved": data["retrieved_count"]
                        })
                    else:
                        st.error(f"API Error: {resp.text}")
                except Exception as e:
                    st.error(f"Error: {e}")

with col2:
    st.info(
        "**How it works:**\n"
        "1. 🔍 **Retriever** — Hybrid search (semantic + keyword)\n"
        "2. 🔗 **Cross-Referencer** — Maps clause relationships\n"
        "3. 📊 **Change Detector** — Diffs document versions\n"
        "4. 📝 **Report Writer** — Writes cited brief"
    )

# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.history:
    latest = st.session_state.history[-1]

    st.divider()
    st.caption(f"📎 Retrieved {latest['retrieved']} chunks from your documents")
    st.markdown(latest["report"])

    # History expander
    if len(st.session_state.history) > 1:
        with st.expander(f"Query history ({len(st.session_state.history) - 1} previous)"):
            for item in reversed(st.session_state.history[:-1]):
                st.markdown(f"**Q:** {item['query']}")
                st.markdown(item["report"])
                st.divider()
