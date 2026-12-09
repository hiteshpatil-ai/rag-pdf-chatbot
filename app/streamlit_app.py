"""Chat UI.  Run:  streamlit run app/streamlit_app.py"""

from pathlib import Path

import streamlit as st

from ragbot.pipeline import RAGPipeline

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")


@st.cache_resource
def load() -> RAGPipeline:
    return RAGPipeline()


p = load()

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Index uploaded PDFs"):
        folder = Path("data/pdfs")
        folder.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (folder / f.name).write_bytes(f.getvalue())
        with st.spinner("Embedding…"):
            report = p.ingest(folder)
        st.success(", ".join(f"{k}: {v}" for k, v in report.items()))
    st.caption(f"{len(p.index.chunks)} chunks from {len(p.index.manifest)} PDFs")
    for name in sorted(p.index.manifest):
        st.write("•", name)
    show_debug = st.toggle("Show retrieval details")
    st.caption(f"LLM: {p.s.llm_provider} · embeddings: {p.embedder.name} · reranker: {p.s.reranker}")

st.title("Ask your PDFs")
if "history" not in st.session_state:
    st.session_state.history = []

for role, content in st.session_state.history:
    st.chat_message(role).markdown(content)

if q := st.chat_input("Ask a question about your documents"):
    st.chat_message("user").markdown(q)
    with st.spinner("Searching…"):
        a = p.ask(q)
    with st.chat_message("assistant"):
        st.markdown(a.text)
        if a.unsupported_sentences:
            st.warning("Some sentences could not be matched to the cited text:\n\n- " + "\n- ".join(a.unsupported_sentences))
        for s in a.sources:
            with st.expander(f"[{s.n}] {s.label}"):
                st.text(s.text)
        if show_debug:
            st.json(a.usage)
    st.session_state.history += [("user", q), ("assistant", a.render())]
