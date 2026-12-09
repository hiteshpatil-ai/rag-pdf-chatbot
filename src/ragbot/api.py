"""FastAPI service.  Run:  uvicorn ragbot.api:app --reload"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline

app = FastAPI(title="RAG PDF Chatbot", version="1.0.0")


@lru_cache(maxsize=1)
def pipeline() -> RAGPipeline:
    return RAGPipeline()


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


class SourceOut(BaseModel):
    n: int
    citation: str
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    grounded: bool
    abstained: bool
    unsupported_sentences: list[str]
    usage: dict


@app.get("/health")
def health():
    p = pipeline()
    return {"status": "ok", "chunks": len(p.index.chunks), "pdfs": sorted(p.index.manifest)}


@app.post("/ingest")
def ingest(folder: str = "data/pdfs"):
    path = Path(folder)
    if not path.is_dir():
        raise HTTPException(404, f"folder not found: {folder}")
    return pipeline().ingest(path)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    a = pipeline().ask(req.question)
    return AskResponse(
        answer=a.text,
        sources=[SourceOut(n=s.n, citation=s.label, text=s.text) for s in a.sources],
        grounded=a.grounded,
        abstained=a.abstained,
        unsupported_sentences=a.unsupported_sentences,
        usage=a.usage,
    )
