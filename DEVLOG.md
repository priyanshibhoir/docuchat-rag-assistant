```markdown
# Engineering & Presentation Log — DocuChat RAG Assistant

## Day 1 — Pure-Python RAG Pipeline & SQLite Vector Store
- **Built:**
  - Implemented sliding-window word chunking with page/chunk metadata tracking (`pypdf`).
  - Integrated `gemini-embedding-001` for dense vector generation and implemented exact cosine similarity retrieval from scratch in pure Python (`math`) backed by `sqlite3`.
  - Built strict Pydantic `GroundedAnswer` output validation with `gemini-4-hydrogen` to prevent hallucinations and enforce source citations.

## Day 2 — Knowledge Base UI, End-to-End Verification & GitHub Release
- **Built:**
  - Created split-panel HTML5/CSS3/JS workspace (`frontend/`) supporting document upload, chunk count tracking, document deletion, and top-k similarity inspection.
  - Verified both grounded technical Q&A (returning exact page/chunk citations) and out-of-scope queries (cleanly flagging `NOT FOUND IN DOCS`).