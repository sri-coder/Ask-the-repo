"""Request logging to SQLite: latency, retrieval vs LLM time, tokens, cache hits.
This is the free, zero-setup stand-in for Langfuse. `/stats` reads it back, so
you can honestly report p50/p95 latency with and without the cache."""
import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np

SCHEMA = """CREATE TABLE IF NOT EXISTS requests (
    ts REAL, endpoint TEXT, query_hash TEXT, latency_ms REAL,
    retrieval_ms REAL, llm_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER,
    cache_hit INTEGER, n_results INTEGER)"""


class RequestLog:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.path)

    def log(self, endpoint, query, latency_ms, retrieval_ms=0.0, llm_ms=0.0,
            prompt_tokens=0, completion_tokens=0, cache_hit=False, n_results=0):
        qh = hashlib.sha256(query.encode()).hexdigest()[:12]  # never store raw queries
        with self._conn() as c:
            c.execute("INSERT INTO requests VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (time.time(), endpoint, qh, latency_ms, retrieval_ms, llm_ms,
                       prompt_tokens, completion_tokens, int(cache_hit), n_results))

    def stats(self) -> dict:
        with self._conn() as c:
            rows = c.execute("SELECT endpoint, latency_ms, cache_hit, prompt_tokens, "
                             "completion_tokens FROM requests").fetchall()
        out = {"total_requests": len(rows), "endpoints": {}}
        for ep in {r[0] for r in rows}:
            sub = [r for r in rows if r[0] == ep]
            entry = {"count": len(sub),
                     "cache_hit_rate": round(sum(r[2] for r in sub) / len(sub), 3),
                     "prompt_tokens_total": sum(r[3] for r in sub),
                     "completion_tokens_total": sum(r[4] for r in sub)}
            for label, flag in (("uncached", 0), ("cached", 1)):
                lat = [r[1] for r in sub if r[2] == flag]
                if lat:
                    entry[label] = {"n": len(lat), "p50_ms": round(float(np.percentile(lat, 50)), 1),
                                    "p95_ms": round(float(np.percentile(lat, 95)), 1)}
            out["endpoints"][ep] = entry
        return out
