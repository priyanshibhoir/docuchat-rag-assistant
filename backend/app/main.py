import json
import sqlite3
from datetime import datetime, timezone
from typing import List
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import init_db, get_db
from app.schemas import DocumentOut, AskRequest, AskResponse, RetrievedChunk
from app.rag_engine import (
    extract_pages,
    chunk_text,
    get_embedding,
    cosine_similarity,
    generate_grounded_answer,
)

init_db()

app = FastAPI(
    title="DocuChat — RAG Knowledge Assistant",
    description="Pure-Python RAG engine with PDF/TXT chunking, Gemini embeddings, cosine similarity retrieval, and grounded citations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {"status": "online", "service": "DocuChat RAG Knowledge Assistant"}


@app.post("/api/upload", response_model=DocumentOut)
async def upload_document(
    file: UploadFile = File(...),
    db: sqlite3.Connection = Depends(get_db),
):
    if not file.filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .pdf, .txt, or .md files are supported.")

    file_bytes = await file.read()
    if len(file_bytes) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size must be under 8 MB.")

    try:
        pages = extract_pages(file.filename, file_bytes)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    if not pages:
        raise HTTPException(status_code=400, detail="No readable text found in document.")

    chunk_items = []
    chunk_counter = 1
    for page_num, page_text in pages:
        for seg in chunk_text(page_text):
            chunk_items.append((page_num, chunk_counter, seg))
            chunk_counter += 1

    # Cap at 40 chunks per file to keep free-tier embedding calls fast
    chunk_items = chunk_items[:40]

    uploaded_at = datetime.now(timezone.utc).isoformat()
    cursor = db.execute(
        "INSERT INTO documents (filename, chunk_count, uploaded_at) VALUES (?, ?, ?)",
        (file.filename, len(chunk_items), uploaded_at),
    )
    doc_id = cursor.lastrowid

    try:
        for page_num, c_idx, seg in chunk_items:
            vec = get_embedding(seg)
            db.execute(
                """
                INSERT INTO chunks (doc_id, filename, page_num, chunk_index, content, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, file.filename, page_num, c_idx, seg, json.dumps(vec)),
            )
        db.commit()
    except Exception as e:
        db.rollback()
        db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        db.commit()
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")

    return DocumentOut(
        id=doc_id,
        filename=file.filename,
        chunk_count=len(chunk_items),
        uploaded_at=uploaded_at,
    )


@app.post("/api/ask", response_model=AskResponse)
def ask_question(payload: AskRequest, db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute("SELECT * FROM chunks").fetchall()
    if not rows:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Upload a PDF or TXT file first.")

    try:
        query_vec = get_embedding(payload.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to embed question: {str(e)}")

    scored: List[RetrievedChunk] = []
    for row in rows:
        doc_vec = json.loads(row["embedding_json"])
        sim = cosine_similarity(query_vec, doc_vec)
        scored.append(
            RetrievedChunk(
                filename=row["filename"],
                page_num=row["page_num"],
                chunk_index=row["chunk_index"],
                similarity=round(sim, 4),
                excerpt=row["content"],
            )
        )

    scored.sort(key=lambda x: x.similarity, reverse=True)
    top_chunks = scored[: payload.top_k]

    try:
        result = generate_grounded_answer(payload.question, top_chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Answer synthesis failed: {str(e)}")

    return AskResponse(
        question=payload.question,
        result=result,
        sources=top_chunks,
    )


@app.get("/api/documents", response_model=List[DocumentOut])
def list_documents(db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    return [
        DocumentOut(
            id=r["id"],
            filename=r["filename"],
            chunk_count=r["chunk_count"],
            uploaded_at=r["uploaded_at"],
        )
        for r in rows
    ]


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int, db: sqlite3.Connection = Depends(get_db)):
    db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    cursor = db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    db.commit()
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "doc_id": doc_id}