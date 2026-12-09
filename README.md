# DocuChat — Grounded RAG Knowledge Assistant

A lightweight Retrieval-Augmented Generation (RAG) web application that indexes PDF, Markdown, and text documents into a local SQLite vector store, retrieves top-k chunks via pure-Python cosine similarity, and synthesizes citation-backed answers using Gemini.

## Architecture
- **Document Chunking & Embedding (`backend/app/rag_engine.py`):** Extracts page-level text via `pypdf`, splits content into overlapping sliding-window chunks, and generates dense vector embeddings with `gemini-embedding-001`.
- **Zero-DLL SQLite Vector Store (`backend/app/database.py`):** Stores document metadata and JSON-serialized embeddings in `sqlite3`, performing exact cosine similarity search in pure Python (`math`) without heavy C-extension vector DB overhead.
- **Anti-Hallucination Citation Synthesis (`backend/app/schemas.py`):** Uses `gemini-4-hydrogen` with Pydantic `GroundedAnswer` schema enforcement (`answer`, `citations`, `found_in_docs`) so answers remain strictly grounded in uploaded sources.
- **Knowledge Base Dashboard (`frontend/`):** Zero-dependency HTML5/CSS3/JS split-panel interface for document indexing, deletion, citation inspection, and similarity score transparency.

## Local Setup (Windows 11)

```bash
# 1. Start Backend (Terminal 1)
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Add GEMINI_API_KEY=your_key inside backend/.env
python -m uvicorn app.main:app --reload

# 2. Start Frontend (Terminal 2)
python -m http.server 5500 --directory frontend