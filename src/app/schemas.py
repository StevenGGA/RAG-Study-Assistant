from pydantic import BaseModel, Field
from typing import List, Optional, Any

class QueryRequest(BaseModel):
    question: str = Field(..., description="User question")
    k: int = Field(4, ge=1, le=20, description="Top-k retrieved chunks")

class Citation(BaseModel):
    source: str
    chunk_index: int
    text_preview: str
    score: Optional[float] = None

class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved_context: str
    used_k: int
    debug: Optional[Any] = None
