"""Retrieve -> build a cited prompt -> generate. Used by the API, the UI and
the generation eval, so what you evaluate is exactly what you serve."""
import time

from retrieval.files import rank_files
from retrieval.search import Retriever

SYSTEM_PROMPT = (
    "You are an assistant that helps people understand and debug the scikit-learn codebase. "
    "Answer ONLY from the numbered context passages. Cite passages like [1] or [2][3] after "
    "the claims they support. If the context does not contain enough information, say "
    "'The context does not contain enough information' and say what is missing. "
    "Do not invent file names, function names, or issue numbers."
)


def source_label(c: dict) -> str:
    if c["kind"] == "code":
        return c["path"] + (f" :: {c['symbol']}" if c.get("symbol") else "")
    if c["kind"] == "doc":
        return c["path"]
    if c["kind"] == "pr":
        return f"PR #{c['pr_number']}"
    if c["kind"] == "issue_comment":
        return f"comment on issue #{c['issue_number']}"
    return f"issue #{c['issue_number']}"


def build_prompt(question: str, chunks: list, max_chars: int = 1800) -> str:
    blocks = [f"[{i}] ({source_label(c)})\n{c['text'][:max_chars]}" for i, c in enumerate(chunks, 1)]
    return (f"Context:\n\n" + "\n\n".join(blocks) +
            f"\n\nQuestion:\n{question}\n\nAnswer concisely and cite passages by number.")


class RAGPipeline:
    def __init__(self, retriever: Retriever, provider=None):
        self.retriever, self.provider = retriever, provider
        self.cfg = retriever.cfg

    def retrieve(self, question: str, k: int | None = None, exclude: dict | None = None) -> list:
        return self.retriever.search(question[: self.cfg["query_max_chars"]], k=k, exclude=exclude)

    def likely_files(self, hits: list, n: int = 5) -> list:
        return rank_files(hits, self.cfg["src_prefix"], self.cfg["use_issue_files"])[:n]

    def ask(self, question: str, exclude: dict | None = None, k_ctx: int | None = None) -> dict:
        if self.provider is None:
            raise RuntimeError("No LLM configured (set `llm:` in the config).")
        t0 = time.perf_counter()
        hits = self.retrieve(question, exclude=exclude)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        ctx = hits[: k_ctx or self.cfg["context_chunks"]]
        prompt = build_prompt(question, ctx)
        resp = self.provider.generate(prompt, system=SYSTEM_PROMPT)
        return {
            "answer": resp.text.strip(),
            "sources": [{"n": i, "label": source_label(c), "kind": c["kind"], "path": c.get("path"),
                         "issue_number": c.get("issue_number"), "pr_number": c.get("pr_number")}
                        for i, c in enumerate(ctx, 1)],
            "likely_files": self.likely_files(hits),
            "retrieval_ms": round(retrieval_ms, 1),
            "llm_ms": round(resp.latency_s * 1000, 1),
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "llm_cached": resp.cached,
            "context_chunks": ctx,
            "prompt": prompt,
        }
