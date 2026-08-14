import streamlit as st
from src.retriever import FAISSRetriever
from src.llm_client import GroqSelfRAGClient
from src.self_rag import self_rag_pipeline
from src.memory import Mem0Manager

# Configure Page
st.set_page_config(
    page_title="Solar System Chatbot",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Clean Modern Chatbot UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Background and Container */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #151c2e 0%, #0a0d16 100%);
        color: #e2e8f0;
    }

    /* Main Header */
    .chat-header {
        text-align: center;
        padding: 1rem 0 0.8rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1.2rem;
    }
    .chat-header h1 {
        font-size: 2.1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .chat-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }
    .badge-bar {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        margin-top: 0.5rem;
    }
    .tech-badge {
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        background: rgba(99, 102, 241, 0.12);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.25);
    }

    /* Expander / Execution Flow Styling */
    .streamlit-expanderHeader {
        background: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        color: #94a3b8 !important;
        transition: all 0.2s ease;
    }
    .streamlit-expanderHeader:hover {
        color: #e2e8f0 !important;
        border-color: rgba(96, 165, 250, 0.4) !important;
        background: rgba(30, 41, 59, 0.8) !important;
    }
    .streamlit-expanderContent {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 0 0 10px 10px !important;
        padding: 1rem !important;
        margin-top: -4px !important;
    }

    /* Flow Step Card */
    .flow-step {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
    }
    .flow-step-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.35rem;
    }
    .flow-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #e2e8f0;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .flow-detail {
        font-size: 0.83rem;
        color: #94a3b8;
        line-height: 1.45;
    }
    .flow-item {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.35rem 0.5rem;
        background: rgba(15, 23, 42, 0.4);
        border-radius: 4px;
        margin-top: 0.3rem;
        font-size: 0.82rem;
    }

    /* Status Pills */
    .pill {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.15rem 0.45rem;
        border-radius: 6px;
    }
    .pill-green {
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .pill-red {
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .pill-yellow {
        background: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.3);
    }
    .pill-blue {
        background: rgba(59, 130, 246, 0.15);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .pill-purple {
        background: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.3);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_resources():
    retriever = FAISSRetriever("solar_system_text.pdf")
    llm_client = GroqSelfRAGClient()
    memory_manager = Mem0Manager()
    return retriever, llm_client, memory_manager


def render_execution_flow(trace: dict):
    """Render strictly the operational execution steps (decisions, filters, scores, memory context)."""
    if not trace:
        return

    memories = trace.get("relevant_memories", [])
    disambiguated = trace.get("disambiguated_query")
    should_ret = trace.get("should_retrieve", False)
    exec_path = trace.get("execution_path", "N/A")
    retry = trace.get("retry_triggered", False)
    retrieved = trace.get("retrieved_passages", [])
    evals = {ev["id"]: ev["isrel"] for ev in trace.get("relevance_evaluations", [])}
    cands = trace.get("candidates", [])
    sel_idx = trace.get("selected_candidate_idx")

    # Step 0: Mem0 Memory & Query Disambiguation (if applicable)
    if memories or disambiguated:
        mem_items_html = ""
        for m in memories:
            mem_text = m.get("memory", "")
            mem_items_html += f"""
            <div class="flow-item">
                <span>🧠 {mem_text}</span>
                <span class="pill pill-purple">Mem0 Stored Fact</span>
            </div>
            """
        
        rewrite_detail = f"<div style='margin-top:0.4rem;'>Rewritten Search Query: <code>{disambiguated}</code></div>" if disambiguated else ""

        st.markdown(
            f"""
            <div class="flow-step">
                <div class="flow-step-header">
                    <span class="flow-title">0. Mem0 Personal Memory Context</span>
                    <span class="pill pill-purple">{len(memories)} Memories Active</span>
                </div>
                <div class="flow-detail">
                    Injected user-specific context and preferences into reasoning pipeline.{rewrite_detail}
                </div>
                {mem_items_html}
            </div>
            """,
            unsafe_allow_html=True
        )

    # Step 1: Retrieval Decision
    ret_pill = '<span class="pill pill-green">Retrieval Triggered</span>' if should_ret else '<span class="pill pill-blue">Zero-Retrieval (Direct)</span>'
    st.markdown(
        f"""
        <div class="flow-step">
            <div class="flow-step-header">
                <span class="flow-title">1. Adaptive Retrieval Decision (<code>[RETRIEVE]</code>)</span>
                {ret_pill}
            </div>
            <div class="flow-detail">
                Execution Path: <code>{exec_path}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Step 2: Agentic Retrieval Loop & Relevance Filter
    if should_ret:
        ret_trace = trace.get("retrieval_trace", [])
        if ret_trace:
            for att_info in ret_trace:
                att_num = att_info.get("attempt", 1)
                att_k = att_info.get("k", 3)
                att_evals = att_info.get("evaluations", [])
                found_rel = att_info.get("found_relevant", False)
                rel_count = sum(1 for e in att_evals if e.get("isrel") == "Relevant")
                status_pill = '<span class="pill pill-green">Relevant Evidence Found</span>' if found_rel else '<span class="pill pill-yellow">All Irrelevant -> Retrying</span>'

                items_html = ""
                for ev in att_evals:
                    p_id = ev.get("id", "")
                    p_score = ev.get("score", 0.0)
                    isrel = ev.get("isrel", "Unknown")
                    isrel_pill = '<span class="pill pill-green">Relevant</span>' if isrel == "Relevant" else '<span class="pill pill-red">Irrelevant</span>'
                    items_html += f"""
                    <div class="flow-item">
                        <span><code>{p_id}</code> &nbsp; <span style="color:#94a3b8; font-family:'JetBrains Mono'; font-size:0.78rem;">Cosine Sim: {p_score:.4f}</span></span>
                        {isrel_pill}
                    </div>
                    """

                st.markdown(
                    f"""
                    <div class="flow-step">
                        <div class="flow-step-header">
                            <span class="flow-title">2. Agentic Retrieval Loop — Attempt #{att_num} (k={att_k})</span>
                            {status_pill}
                        </div>
                        <div class="flow-detail">
                            Evaluated <strong>{len(att_evals)}</strong> passages with <code>[ISREL]</code> — <strong>{rel_count}</strong> passed relevance critique.
                        </div>
                        {items_html}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        else:
            # Fallback single view
            relevant_count = sum(1 for ev in evals.values() if ev == "Relevant")
            items_html = ""
            for p in retrieved:
                p_id = p.get("id", "")
                p_score = p.get("score", 0.0)
                isrel = evals.get(p_id, "Unknown")
                isrel_pill = '<span class="pill pill-green">Relevant</span>' if isrel == "Relevant" else '<span class="pill pill-red">Irrelevant</span>'
                items_html += f"""
                <div class="flow-item">
                    <span><code>{p_id}</code> &nbsp; <span style="color:#94a3b8; font-family:'JetBrains Mono'; font-size:0.78rem;">Cosine Sim: {p_score:.4f}</span></span>
                    {isrel_pill}
                </div>
                """
            st.markdown(
                f"""
                <div class="flow-step">
                    <div class="flow-step-header">
                        <span class="flow-title">2. FAISS Vector Search & Relevance Filter (<code>[ISREL]</code>)</span>
                        <span class="pill pill-blue">{len(retrieved)} Passages</span>
                    </div>
                    {items_html}
                </div>
                """,
                unsafe_allow_html=True
            )

    # Step 3: Candidate Generation & Support Verification
    if cands:
        cands_items_html = ""
        for idx, cand in enumerate(cands):
            p_id = cand.get("passage_id", "N/A")
            issup = cand.get("issup", "N/A")
            is_winner = (idx == sel_idx)

            if issup == "Fully supported":
                issup_pill = '<span class="pill pill-green">Fully Supported</span>'
            elif issup == "Partially supported":
                issup_pill = '<span class="pill pill-yellow">Partially Supported</span>'
            else:
                issup_pill = '<span class="pill pill-red">No Support</span>'

            winner_pill = ' <span class="pill pill-purple">🏆 Selected Best</span>' if is_winner else ''

            cands_items_html += f"""
            <div class="flow-item">
                <span>Candidate #{idx+1} <span style="color:#94a3b8; font-size:0.78rem;">(conditioned on <code>{p_id}</code>)</span></span>
                <span>{issup_pill}{winner_pill}</span>
            </div>
            """

        st.markdown(
            f"""
            <div class="flow-step">
                <div class="flow-step-header">
                    <span class="flow-title">3. Support Grounding & Selection (<code>[ISSUP]</code> / <code>[ISUSE]</code>)</span>
                    <span class="pill pill-green">Candidate #{sel_idx+1 if sel_idx is not None else 1} Chosen</span>
                </div>
                <div class="flow-detail">
                    Generated and ranked <strong>{len(cands)}</strong> grounded answer candidate(s).
                </div>
                {cands_items_html}
            </div>
            """,
            unsafe_allow_html=True
        )


def main():
    # Initialize Core Resources
    try:
        retriever, llm_client, memory_manager = get_resources()
    except Exception as e:
        st.error(f"⚠️ Error initializing resources: {e}. Please check your `.env` configuration (GROQ_API_KEY).")
        return

    # Session State for User ID and Conversation
    if "user_id" not in st.session_state:
        st.session_state.user_id = "default_user"
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar: Memory & Diagnostics
    with st.sidebar:
        st.markdown("### 🧠 Mem0 Personalized Memory")
        st.caption(f"User Session: `{st.session_state.user_id}`")
        
        user_input_id = st.text_input("User ID", value=st.session_state.user_id)
        if user_input_id != st.session_state.user_id:
            st.session_state.user_id = user_input_id
            st.rerun()

        mem_key_input = st.text_input(
            "Mem0 API Key",
            type="password",
            value=memory_manager.api_key or "",
            placeholder="m0-..."
        )
        if mem_key_input and mem_key_input != (memory_manager.api_key or ""):
            if memory_manager.set_api_key(mem_key_input):
                st.success("Mem0 API Key connected!")
                st.rerun()

        if memory_manager.is_active():
            st.success("🟢 Mem0 Memory Active")
            with st.expander("Stored Memories for User", expanded=False):
                user_mems = memory_manager.get_all_memories(user_id=st.session_state.user_id)
                if user_mems:
                    for m in user_mems:
                        st.markdown(f"- {m.get('memory')}")
                    if st.button("🗑️ Clear All Memories", key="clear_mem"):
                        memory_manager.clear_all_memories(user_id=st.session_state.user_id)
                        st.toast("Memories cleared!")
                        st.rerun()
                else:
                    st.info("No memories stored yet. Converse with the bot to build memory!")
        else:
            st.info("⚪ Memory layer in standby. Add `MEM0_API_KEY` to enable personalization.")

        st.markdown("---")
        st.markdown("### 💡 Sample Prompts")
        sample_questions = [
            "What process generates energy in the core of the Sun?",
            "What is the largest volcano in the Solar System?",
            "Which moon of Saturn has methane lakes?",
            "What is the Great Red Spot on Jupiter?",
            "2 + 2",
            "What space suit brand did Margaret Hamilton wear while designing Apollo software?"
        ]
        for q in sample_questions:
            if st.button(f"📌 {q}", key=f"btn_{q}"):
                st.session_state.sample_query = q
                st.rerun()

        st.markdown("---")
        if st.button("🔄 Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    # Header Area
    st.markdown("""
    <div class="chat-header">
        <h1>🪐 Solar System Knowledge Assistant</h1>
        <p>From-scratch Self-RAG (Self-Reflective RAG) with Dense Vector Search & Agentic Loop</p>
        <div class="badge-bar">
            <span class="tech-badge">Self-RAG (ICLR '24)</span>
            <span class="tech-badge">FAISS Cosine Similarity</span>
            <span class="tech-badge">55 Solar System Documents</span>
            <span class="tech-badge">Agentic Retry Loop</span>
            <span class="tech-badge">Mem0 Context Memory</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Render Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "trace" in msg and msg["trace"]:
                with st.expander("⚡ Inspect Self-RAG Reflection Flow", expanded=False):
                    render_execution_flow(msg["trace"])

    # Handle Input from Chat or Sample Button
    prompt = None
    if "sample_query" in st.session_state:
        prompt = st.session_state.pop("sample_query")
    else:
        prompt = st.chat_input("Ask any question about the Solar System...")

    if prompt:
        # Display user question
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Process with Self-RAG Pipeline
        with st.chat_message("assistant"):
            with st.spinner("Reflecting & grounding answer..."):
                response = self_rag_pipeline(
                    question=prompt,
                    retriever=retriever,
                    llm_client=llm_client,
                    memory_manager=memory_manager,
                    user_id=st.session_state.user_id,
                    k=3
                )

                answer = response.get("answer", "No answer generated.")
                trace = response.get("trace", {})

                st.markdown(answer)
                with st.expander("⚡ Inspect Self-RAG Reflection Flow", expanded=True):
                    render_execution_flow(trace)

                # Save assistant response to state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "trace": trace
                })


if __name__ == "__main__":
    main()
