# DocTraceAI - Multi-PDF Grounded Q&A System

A modular Retrieval-Augmented Generation (RAG) application built with Python, LangChain (LCEL), ChromaDB, and Groq that answers questions strictly from uploaded PDF documents with exact file and page citations.
![alt text](image.png)
## Features (v1.0 - Current Release)
- **Multi-PDF Ingestion:** Upload up to 5 PDFs simultaneously with automatic metadata tagging (`source` filename & `page` number).
- **MMR Semantic Retrieval:** Uses Maximum Marginal Relevance (`k=4`, `fetch_k=12`) over `Chroma` vector embeddings (`all-MiniLM-L6-v2`) to balance relevance and context diversity.
- **Strict Grounding:** Enforces zero-hallucination guardrails refuses out-of-context queries and cites exact source files and page numbers.
- **Multi-Session Chat UI:** Streamlit interface with cached embedding loading (`@st.cache_resource`) and switchable chat sessions.

## Upcoming Roadmap (v2.0 - In Development)
- [ ] **Hybrid Search:** Combining sparse keyword retrieval (`BM25`) with dense vector search (`Chroma`) via `EnsembleRetriever` for exact code/ID matching.
- [ ] **Conversational Memory:** Context-aware follow-up queries using `MessagesPlaceholder`.
- [ ] **Structured Citations:** Enforcing deterministic JSON responses (`answer`, `citations`, `confidence`) using `Pydantic`.
- [ ] **Automated Evaluation:** Benchmark script measuring retrieval hit-rate and answer faithfulness.

## Project Structure
```text
├── main.py          # Core RAG ingestion, Chroma indexing, MMR retriever, and LCEL chain
├── uimain.py        # Streamlit multi-session frontend and resource caching
├── pyproject.toml   # Project dependencies (managed via uv)
└── .gitignore       # Excludes .env, .venv, and local caches
