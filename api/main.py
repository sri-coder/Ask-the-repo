"""FastAPI service.

    ATR_CONFIG=configs/ast_hybrid_rerank.yaml uvicorn api.main:app --port 8000

POST /search  {"query": "...", "top_k": 10}   retrieval only (no LLM needed)
POST /ask     {"query": "...", "top_k": 6}    retrieval + cited answer
GET  /stats                                    latency / token / cache numbers
GET  /health
"""
import os
import threading
import time
from collections import OrderedDict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.logging_db import RequestLog
from llm.factory import get_provider
from rag.common import data_dir, load_config
from rag.pipeline import RAGPipeline, source_label
from retrieval.search import Retriever

CACHE_SIZE = 256


class Query(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=10, ge=1, le=50)


def build_pipeline() -> RAGPipeline:
    cfg = load_config(os.getenv("ATR_CONFIG", "configs/ast_hybrid.yaml"))
    provider = None
    try:
        provider = get_provider(cfg["llm"])
    except Exception as exc:  # retrieval-only mode is still useful
        print(f"LLM unavailable ({exc}); /ask disabled, /search still works.")
    return RAGPipeline(Retriever(cfg), provider)


def create_app(pipeline: RAGPipeline | None = None, db_path=None) -> FastAPI:
    app = FastAPI(title="Ask the Repo")
    state = {"pipe": pipeline}
    log = RequestLog(db_path or data_dir() / "logs" / "requests.sqlite")
    cache, lock = OrderedDict(), threading.Lock()

    def pipe() -> RAGPipeline:
        if state["pipe"] is None:
            state["pipe"] = build_pipeline()
        return state["pipe"]

    def cache_get(key):
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        return None

    def cache_put(key, value):
        with lock:
            cache[key] = value
            if len(cache) > CACHE_SIZE:
                cache.popitem(last=False)

    @app.get("/health")
    def health():
        return {"status": "ok", "llm": pipe().provider.name if pipe().provider else None,
                "chunks": len(pipe().retriever.chunks)}

    @app.post("/search")
    def search(q: Query):
        t0 = time.perf_counter()
        key = ("search", q.query, q.top_k)
        cached = cache_get(key)
        if cached:
            ms = (time.perf_counter() - t0) * 1000
            log.log("search", q.query, ms, cache_hit=True, n_results=len(cached["results"]))
            return {**cached, "latency_ms": round(ms, 1), "cache_hit": True}
        p = pipe()
        hits = p.retrieve(q.query, k=max(q.top_k, 30))
        ms = (time.perf_counter() - t0) * 1000
        body = {
            "results": [{"rank": h["rank"], "kind": h["kind"], "label": source_label(h),
                         "path": h.get("path"), "symbol": h.get("symbol"),
                         "issue_number": h.get("issue_number"), "pr_number": h.get("pr_number"),
                         "score": h["score"], "snippet": h["text"][:300]} for h in hits[: q.top_k]],
            "likely_files": p.likely_files(hits),
        }
        cache_put(key, body)
        log.log("search", q.query, ms, retrieval_ms=ms, n_results=len(body["results"]))
        return {**body, "latency_ms": round(ms, 1), "cache_hit": False}

    @app.post("/ask")
    def ask(q: Query):
        p = pipe()
        if p.provider is None:
            raise HTTPException(503, "No LLM configured/available. Use /search, or fix the `llm:` config.")
        t0 = time.perf_counter()
        key = ("ask", q.query, q.top_k)
        cached = cache_get(key)
        if cached:
            ms = (time.perf_counter() - t0) * 1000
            log.log("ask", q.query, ms, cache_hit=True, n_results=len(cached["sources"]))
            return {**cached, "latency_ms": round(ms, 1), "cache_hit": True}
        try:
            res = p.ask(q.query, k_ctx=q.top_k)
        except Exception as exc:
            raise HTTPException(502, f"LLM call failed: {exc}") from exc
        ms = (time.perf_counter() - t0) * 1000
        body = {k: res[k] for k in ("answer", "sources", "likely_files", "retrieval_ms", "llm_ms",
                                    "prompt_tokens", "completion_tokens")}
        cache_put(key, body)
        log.log("ask", q.query, ms, res["retrieval_ms"], res["llm_ms"], res["prompt_tokens"],
                res["completion_tokens"], n_results=len(res["sources"]))
        return {**body, "latency_ms": round(ms, 1), "cache_hit": False}

    @app.get("/stats")
    def stats():
        return log.stats()

    return app


app = create_app()
