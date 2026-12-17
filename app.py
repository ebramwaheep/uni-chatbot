import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    load_knowledge_base,
    retrieve_chunks,
    rewrite_query_with_history,
    stream_answer,
)
from sovereign_client import SovereignClient

logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="UFE Student Assistant", page_icon="🎓")

BASE_DIR = Path(__file__).resolve().parent
KB_PATH = BASE_DIR / "knowledge_base.json"

# Load SovereignEG API key (works both locally with .env and online on Streamlit Cloud)
load_dotenv(BASE_DIR / ".env")
api_key = os.getenv("SOVEREIGNEG_API_KEY") or os.getenv("SOVEREIGN_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["SOVEREIGNEG_API_KEY"]
    except Exception:
        pass

if not api_key:
    st.error("SOVEREIGNEG_API_KEY not found. Check your .env file or Streamlit secrets.")
    st.stop()


@st.cache_resource
def get_client(key: str) -> SovereignClient:
    return SovereignClient(api_key=key, timeout=60.0)


@st.cache_data
def get_kb(_mtime: float):
    # _mtime refreshes cache automatically whenever knowledge_base.json is rebuilt
    return load_knowledge_base(KB_PATH)


if not KB_PATH.exists():
    st.error("knowledge_base.json not found. Run `python ingest.py` first.")
    st.stop()

client = get_client(api_key)
records, norm_matrix, _ = get_kb(KB_PATH.stat().st_mtime)

st.title("🎓 UFE Student Assistant")
st.caption(
    "Ask anything about UFE Bachelor's & Master's programs, courses, tuition fees, scholarships, "
    "dorms, admissions, or El Shorouk campus rooms, labs & offices."
)

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    show_sources = st.toggle("Show retrieved knowledge sections", value=False)
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(
        "Answers are grounded in official UFE brochures, ufe.edu.eg, and the verified El Shorouk campus directory. "
        "For official registration policies, contact Student Affairs or call 17054."
    )

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new student question
if prompt := st.chat_input("Ask about programs, courses, tuition, scholarships, dorms, rooms, or offices..."):
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching UFE knowledge base..."):
                search_query = rewrite_query_with_history(
                    client=client,
                    query=prompt,
                    history=prior_history,
                )
                retrieved = retrieve_chunks(
                    client=client,
                    query=search_query,
                    records=records,
                    norm_matrix=norm_matrix,
                )

            answer = st.write_stream(
                stream_answer(
                    client=client,
                    question=prompt,
                    retrieved=retrieved,
                    history=prior_history,
                )
            )

            if show_sources and retrieved:
                with st.expander(f"Retrieved sections ({len(retrieved)})"):
                    if search_query != prompt:
                        st.caption(f"Rewritten search query: `{search_query}`")
                    for item in retrieved:
                        st.markdown(
                            f"- **{item['specialization']} — {item['section']}** "
                            f"(similarity: `{item['score']:.3f}`)"
                        )
        except Exception as exc:
            logging.exception("Error answering student question")
            answer = f"Sorry, something went wrong while searching the knowledge base: {exc}"
            st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
