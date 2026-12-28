from pathlib import Path
import streamlit as st
import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="University Knowledge RAG Assistant")
st.title("University Knowledge RAG Assistant")
st.caption("Student Code: DAS018534")

@st.cache_resource
def load_rag():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks, sources = [], []

    for path in sorted(Path("data").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for part in splitter.split_text(text):
            chunks.append(part)
            sources.append(path.name)

    if not chunks:
        return model, None, [], []

    emb = model.encode(chunks, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return model, index, chunks, sources

model, index, chunks, sources = load_rag()
query = st.text_input("Ask a question about university rules, exams, or timings:")

if query:
    if index is None:
        st.warning("No .txt files found inside the data/ folder.")
    else:
        q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
        k = min(2, len(chunks))
        scores, ids = index.search(q_emb, k=k)

        st.subheader("Top Matching Knowledge Snippets")
        for score, idx in zip(scores[0], ids[0]):
            st.info(f"**Source:** `{sources[idx]}` | **Match Score:** `{score:.2f}`\n\n{chunks[idx]}")
            
