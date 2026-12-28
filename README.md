# University Knowledge RAG Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers student queries about university regulations, attendance rules, exam grading, and library timings with source citations.

## Architecture
1. **Knowledge Base:** Sample university documents (`data/academic_regulations.txt`)
2. **Chunking:** `RecursiveCharacterTextSplitter` (chunk size 400, overlap 80)
3. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
4. **Vector Store:** FAISS (`IndexFlatIP` with normalized embeddings)
5. **UI:** Streamlit web app displaying top matching snippets and source filenames

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Sample Queries
- What is the minimum attendance required for exams?
- What are the library timings and overdue fine?
- How many days do I have to apply for re-evaluation?
