import streamlit as st
from rag_pipeline import CounsellingRAGPipeline

st.set_page_config(
    page_title="Undergraduate Counselling Support Chatbot",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Undergraduate Student Counselling Support Chatbot")
st.caption(
    "Ontology-Enhanced RAG Assistant powered by Ollama & Owlready2 | "
    "Informational & preliminary guidance only — not a substitute for professional counselling."
)

with st.sidebar:
    st.header("⚙️ System Configuration")
    llm_model = st.text_input("Ollama Local Model", value="llama3.2")
    temperature = st.slider("LLM Temperature", min_value=0.0, max_value=0.7, value=0.1, step=0.05)
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=6, value=3)
    score_threshold = st.slider("Similarity Threshold", min_value=0.1, max_value=0.8, value=0.35, step=0.05)
    use_ontology = st.toggle("Enable Ontology Enhancement", value=True)

    st.divider()
    st.subheader("🧪 Sample Test Prompts")
    sample_prompts = [
        "I have two exams next week, can't sleep, and my revision plan is falling apart.",
        "I am falling behind on my coursework deadlines and need academic advising.",
        "I just moved away from home and feel lonely and overwhelmed adjusting to university.",
        "How do I book a confidential appointment with the university counselling service?",
        "Can the university waive my library fines if I lost my hostel key?",
        "Help me",
    ]
    for idx, sp in enumerate(sample_prompts):
        if st.button(f"Test {idx+1}: {sp[:42]}...", key=f"sample_{idx}", use_container_width=True):
            st.session_state["prefill_prompt"] = sp

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()


@st.cache_resource
def load_pipeline(model_name: str, temp: float, k: int, thresh: float):
    return CounsellingRAGPipeline(
        llm_model=model_name,
        temperature=temp,
        top_k=k,
        score_threshold=thresh,
    )


try:
    pipeline = load_pipeline(llm_model, temperature, top_k, score_threshold)
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.info("Make sure you ran `python src/build_ontology.py`, `python src/ingest_kb.py`, and started Ollama.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am your Undergraduate Student Support Assistant. You can ask me about "
                "**study planning**, **exam stress & time management**, **adjusting to university life**, "
                "or **university counselling & academic advising services**.\n\n"
                "*Note: I provide preliminary informational support only, not clinical diagnosis or therapy.*"
            ),
            "meta": None,
        }
    ]

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            meta = msg["meta"]
            with st.expander("🔍 Inspect Ontology Reasoning & Retrieved RAG Sources"):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Ontology Analysis**")
                    st.json({
                        "status": meta["status"],
                        "matched_class": meta["ontology"]["matched_class"],
                        "matched_keywords": meta["ontology"]["matched_keywords"],
                        "recommended_resources": [r["title"] for r in meta["ontology"]["recommended_resources"]],
                        "referral_services": [r["title"] for r in meta["ontology"]["referral_services"]],
                    })
                with col2:
                    st.markdown("**Retrieved Knowledge Base Chunks**")
                    if meta["retrieved_chunks"]:
                        for ch in meta["retrieved_chunks"]:
                            st.markdown(
                                f"- **{ch['source_file']}** (`{ch['section']}`) — "
                                f"Similarity: `{ch['score']}`"
                            )
                            st.caption(ch["content"][:220] + "...")
                    else:
                        st.caption("No chunks retrieved (abstention, clarification, or crisis gate triggered).")

prefill = st.session_state.pop("prefill_prompt", None)
user_input = st.chat_input("Ask a question about studies, exams, wellbeing, or support services...")
prompt = prefill or user_input

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Querying ontology, searching knowledge base, and generating grounded response..."):
            try:
                result = pipeline.answer(prompt, use_ontology=use_ontology)
                st.markdown(result["answer"])
                with st.expander("🔍 Inspect Ontology Reasoning & Retrieved RAG Sources", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Ontology Analysis**")
                        st.json({
                            "status": result["status"],
                            "matched_class": result["ontology"]["matched_class"],
                            "matched_keywords": result["ontology"]["matched_keywords"],
                            "recommended_resources": [r["title"] for r in result["ontology"]["recommended_resources"]],
                            "referral_services": [r["title"] for r in result["ontology"]["referral_services"]],
                        })
                    with col2:
                        st.markdown("**Retrieved Knowledge Base Chunks**")
                        if result["retrieved_chunks"]:
                            for ch in result["retrieved_chunks"]:
                                st.markdown(
                                    f"- **{ch['source_file']}** (`{ch['section']}`) — "
                                    f"Similarity: `{ch['score']}`"
                                )
                                st.caption(ch["content"][:220] + "...")
                        else:
                            st.caption("No chunks retrieved (abstention, clarification, or crisis gate triggered).")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": result["answer"],
                    "meta": result,
                })
            except Exception as err:
                st.error(f"Pipeline execution error: {err}")
