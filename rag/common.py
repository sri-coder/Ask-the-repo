"""Config loading, paths, and tiny IO helpers shared by every stage.

Everything an experiment varies lives in one YAML config (see configs/).
A config can inherit from another with `base: baseline.yaml`, so an experiment
file only states what it changes -- that makes the experiment table in your
README trivially reproducible.
"""
import json
import os
import re
from copy import deepcopy
from pathlib import Path

import yaml

DEFAULTS = {
    "name": "unnamed",
    "chunking": "ast",                       # ast | fixed
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "vector_store": "faiss",                 # faiss | qdrant
    "retrieval": "hybrid",                   # vector | bm25 | hybrid
    "reranker": None,                        # e.g. cross-encoder/ms-marco-MiniLM-L-6-v2
    "retrieve_chunks": 50,                   # chunks returned by retrieval
    "rerank_candidates": 30,                 # how many chunks the reranker re-scores
    "rrf_k": 60,                             # reciprocal-rank-fusion constant
    "query_max_chars": 1500,                 # long issue text is truncated for retrieval
    "src_prefix": "sklearn/",
    "use_issue_files": True,                 # past issues/PRs vote for the files they fixed
    "context_chunks": 6,                     # chunks given to the LLM
    "llm": {"provider": "ollama", "model": "qwen2.5:3b"},
    "judge": None,                           # None -> reuse `llm`
}


def data_dir() -> Path:
    return Path(os.getenv("ATR_DATA_DIR", "data"))


def runs_dir() -> Path:
    return Path(os.getenv("ATR_RUNS_DIR", "runs"))


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()


def _merge(base: dict, over: dict) -> dict:
    out = deepcopy(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val)
        else:
            out[key] = val
    return out


def load_config(path) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("base", None)
    cfg = load_config(path.parent / base) if base else deepcopy(DEFAULTS)
    cfg = _merge(cfg, raw)
    if "name" not in raw:
        cfg["name"] = path.stem
    return cfg


def corpus_path(cfg: dict) -> Path:
    return data_dir() / "corpus" / cfg["chunking"] / "chunks.jsonl"


def index_dir(cfg: dict) -> Path:
    return data_dir() / "index" / f"{cfg['chunking']}__{slug(cfg['embedding_model'])}"


def eval_set_path() -> Path:
    return data_dir() / "eval" / "eval_set.jsonl"


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_eval_set(split: str = "all", limit: int | None = None) -> list:
    rows = read_jsonl(eval_set_path())
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows[:limit] if limit else rows


def exclude_for(question: dict) -> dict:
    """Leakage guard. When answering an eval question, retrieval must not see
    the issue itself, its fix PR, or anything that became public after the
    issue was opened."""
    return {
        "issue_number": question["issue_number"],
        "pr_number": question["pr_number"],
        "before": question["issue_created_at"],
    }
