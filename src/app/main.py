import os
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from .schemas import QueryRequest, QueryResponse, Citation
from ..retriever.index import get_client, get_embedding_function, get_collection, query as query_index
from ..models.generator import LocalGenerator

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chromadb")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "3000"))
COLLECTION_NAME = "study_docs"

app = FastAPI(title="RAG Study Assistant", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy globals
_client = None
_collection = None
_generator = None

@app.on_event("startup")
def _startup():
    global _client, _collection, _generator
    _client = get_client(CHROMA_DIR)
    emb_fn = get_embedding_function(EMBEDDING_MODEL)
    _collection = get_collection(_client, COLLECTION_NAME, emb_fn)
    _generator = LocalGenerator()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    k = req.k or TOP_K
    docs, metas, dists = query_index(_collection, req.question, k=k)
    # Build contexts with a char budget
    contexts: List[str] = []
    citations: List[Citation] = []
    total_chars = 0
    for i, (text, meta, dist) in enumerate(zip(docs, metas, dists)):
        preview = (text[:160] + "…") if len(text) > 160 else text
        citations.append(Citation(
            source=str(meta.get("source", "unknown")),
            chunk_index=int(meta.get("chunk_index", i)),
            text_preview=preview,
            score=float(dist) if dist is not None else None
        ))
        if total_chars + len(text) <= MAX_CONTEXT_CHARS:
            contexts.append(text)
            total_chars += len(text)

    if not contexts:
        return QueryResponse(
            answer="I don't have enough information in the materials to answer.",
            citations=citations,
            retrieved_context="",
            used_k=0,
            debug={"note":"no contexts under MAX_CONTEXT_CHARS"}
        )

    prompt = _generator.build_prompt(req.question, contexts)
    answer = _generator.generate(prompt)

    joined_context = "\n\n---\n\n".join(contexts)
    return QueryResponse(
        answer=answer.strip(),
        citations=citations,
        retrieved_context=joined_context,
        used_k=len(contexts),
        debug={"top_k_requested": k}
    )
