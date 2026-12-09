from typing import List
from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: int
    filename: str
    chunk_count: int
    uploaded_at: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=6)


class RetrievedChunk(BaseModel):
    filename: str
    page_num: int
    chunk_index: int
    similarity: float
    excerpt: str


class GroundedAnswer(BaseModel):
    answer: str = Field(
        ...,
        description="Direct answer grounded strictly in the provided document chunks. If the answer is not in the context, state that clearly.",
    )
    citations: List[str] = Field(
        ...,
        description="List of exact source references used, e.g. ['notes.pdf - Page 2 (Chunk 4)'].",
    )
    found_in_docs: bool = Field(
        ...,
        description="True if the uploaded documents contained enough information to answer the question, False otherwise.",
    )


class AskResponse(BaseModel):
    question: str
    result: GroundedAnswer
    sources: List[RetrievedChunk]