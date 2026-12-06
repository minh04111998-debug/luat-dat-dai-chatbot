from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    LLM_MODEL,
    load_gemini_api_key,
)
from rag_engine import LegalRAGEngine, serialize_sources
from retriever import LegalRetriever

STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
    title="Chatbot Tra cứu Dự thảo Luật Đất đai 2026",
    description="RAG Chatbot sử dụng Structure-aware Chunking + Qdrant + Gemini",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_retriever: LegalRetriever | None = None
_engine: LegalRAGEngine | None = None


def get_engine() -> LegalRAGEngine:
    global _retriever, _engine
    if _engine is None:
        api_key = load_gemini_api_key()
        _retriever = LegalRetriever(api_key=api_key)
        _engine = LegalRAGEngine(api_key=api_key, retriever=_retriever)
    return _engine


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    dieu_filter: int | None = Field(default=None, ge=1, le=112)
    chuong_filter: str | None = None


class ChatRequest(BaseModel):
    session_id: str | None = None
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    dieu_filter: int | None = Field(default=None, ge=1, le=112)
    chuong_filter: str | None = None


@app.get("/")
def index() -> FileResponse:
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
def api_health() -> dict:
    try:
        engine = get_engine()
        info = engine.retriever.health()
        info.update(
            {
                "llm_model": LLM_MODEL,
                "embedding_model": EMBEDDING_MODEL,
                "collection": COLLECTION_NAME,
            }
        )
        return info
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {exc}") from exc


@app.get("/api/catalog")
def api_catalog() -> dict:
    engine = get_engine()
    return engine.retriever.get_catalog()


@app.get("/api/articles/{dieu_so}")
def api_article(dieu_so: int) -> dict:
    engine = get_engine()
    article = engine.retriever.get_article(dieu_so)
    if article is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Điều {dieu_so}")
    return article


@app.post("/api/search")
def api_search(req: SearchRequest) -> dict:
    engine = get_engine()
    res = engine.retriever.retrieve(
        req.query,
        top_k=req.top_k,
        dieu_filter=req.dieu_filter,
        chuong_filter=req.chuong_filter,
    )
    return {
        "query": req.query,
        "sources": serialize_sources(res["chunks"]),
        "detected_intent": res["detected_intent"],
        "applied_filters": res["applied_filters"],
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict:
    engine = get_engine()
    sid = (req.session_id or "").strip() or str(uuid.uuid4())
    return engine.chat(
        session_id=sid,
        query=req.query.strip(),
        top_k=req.top_k,
        dieu_filter=req.dieu_filter,
        chuong_filter=req.chuong_filter,
    )


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    engine = get_engine()
    sid = (req.session_id or "").strip() or str(uuid.uuid4())

    def event_stream():
        for event in engine.chat_stream(
            session_id=sid,
            query=req.query.strip(),
            top_k=req.top_k,
            dieu_filter=req.dieu_filter,
            chuong_filter=req.chuong_filter,
        ):
            payload = json.dumps(event, ensure_ascii=False)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/api/sessions/{session_id}")
def api_clear_session(session_id: str) -> dict:
    engine = get_engine()
    engine.clear_session(session_id)
    return {"status": "ok", "session_id": session_id}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run Land Law 2026 RAG Chatbot Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
