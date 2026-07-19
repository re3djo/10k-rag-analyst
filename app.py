"""
app.py — 10-K Analyst: RAG chatbot over the 2025 Alphabet, Amazon, and
Microsoft Form 10-K filings.

Final submission build. Model: gpt-4.1-mini — selected by a three-model
comparison (gpt-4.1-mini / gpt-4o-mini / gemini-3.5-flash) on identical
retrieved context, graded 0-100 against a verified answer key. Retrieval:
hybrid BM25 + FAISS with per-company subquery decomposition, table-neighbor
expansion, and a coverage check (see rag_core.py).

Run:  streamlit run app.py
The OpenAI API key is entered in the sidebar (or via OPENAI_API_KEY) —
it is never stored in the code or on disk.
"""

import os
import time

import streamlit as st

import rag_core

MODEL = "gpt-4.1-mini"

st.set_page_config(page_title="10-K Analyst", page_icon="📊", layout="wide")
st.title("📊 10-K Analyst")
st.caption(
    "Ask about the FY2025 Form 10-K filings of Alphabet (Google), Amazon, "
    "and Microsoft — figures, segments, risks, and cross-company comparisons, "
    "with page citations."
)

with st.sidebar:
    st.header("🔑 API key")
    if not os.environ.get("OPENAI_API_KEY"):
        key = st.text_input(
            "OpenAI API key", type="password",
            help="Used only for this session; never stored or logged.",
        )
        if key:
            os.environ["OPENAI_API_KEY"] = key.strip()
    if not os.environ.get("OPENAI_API_KEY"):
        st.info("Paste your OpenAI API key to start.")
        st.stop()
    st.success("Key set ✓")
    st.divider()
    st.caption(f"Model: `{MODEL}` · temperature 0 · "
               "hybrid BM25+semantic retrieval")


@st.cache_resource(show_spinner="Building / loading the document index…")
def get_index():
    return rag_core.build_index()


index = get_index()
st.caption(
    f"Index ready · {len(index.chunks)} chunks · "
    f"{', '.join(index.companies)}"
)

if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("e.g. Which company spent the most on capex relative to revenue?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history_text = "\n\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content'][:600]}"
        for m in st.session_state.messages[-7:-1]
    )

    t0 = time.time()
    with st.chat_message("assistant"):
        with st.spinner("Reading the filings…"):
            try:
                text, docs, debug = rag_core.answer(
                    index, question, mode="improved", policy="scenario",
                    llm_model=MODEL, history_text=history_text,
                )
            except Exception as e:
                text, docs = f"⚠️ Something went wrong: {e}", []
        st.markdown(text)
        st.caption(f"{time.time() - t0:.1f}s · {len(docs)} excerpts consulted")
        if docs:
            with st.expander("📄 Sources used for this answer"):
                seen = set()
                for d in docs:
                    tag = (d.metadata.get("company", "?"),
                           rag_core.page_label(d))
                    if tag in seen:
                        continue
                    seen.add(tag)
                    st.markdown(f"- **{tag[0]}**, page {tag[1]} · "
                                f"`{d.metadata.get('source_file', '')}`")

    st.session_state.messages.append({"role": "assistant", "content": text})
