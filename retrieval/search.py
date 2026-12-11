"""The retriever: vector, BM25, or hybrid (reciprocal rank fusion), with an
optional cross-encoder rerank, and a leakage-safe `exclude` filter.

    retriever = Retriever(cfg)
    hits = retriever.search("KMeans fails with n_init='auto'", exclude={...})
"""
import numpy as np

from index.embedder import load_embedder
from index.stores import FaissStore, QdrantStore
from rag.common import corpus_path, index_dir, read_jsonl
from retrieval.rerank import load_reranker
from retrieval.tokenize import tokenize


class Retriever:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.chunks = read_jsonl(corpus_path(cfg))
        n = len(self.chunks)
        self.issue_no = np.array([c.get("issue_number") or -1 for c in self.chunks])
        self.pr_no = np.array([c.get("pr_number") or -1 for c in self.chunks])
        self.visible = np.array([c.get("visible_from") or "" for c in self.chunks], dtype=object)
        self.mode = cfg["retrieval"]
        self.embedder = self.store = self.bm25 = None

        if self.mode in ("vector", "hybrid"):
            idx = index_dir(cfg)
            vecs = np.load(idx / "embeddings.npy")
            if len(vecs) != n:
                raise ValueError(f"Index/corpus mismatch ({len(vecs)} vs {n}); rebuild the index.")
            self.embedder = load_embedder(cfg["embedding_model"])
            self.store = (QdrantStore(idx / "qdrant") if cfg["vector_store"] == "qdrant"
                          else FaissStore(vecs))
        if self.mode in ("bm25", "hybrid"):
            from rank_bm25 import BM25Okapi

            self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.reranker = load_reranker(cfg.get("reranker"))

    # ---- filtering ---------------------------------------------------------
    def allowed_mask(self, exclude: dict | None) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if not exclude:
            return mask
        if exclude.get("issue_number") is not None:
            mask &= self.issue_no != exclude["issue_number"]
        if exclude.get("pr_number") is not None:
            mask &= self.pr_no != exclude["pr_number"]
        before = exclude.get("before")
        if before:
            mask &= np.array([(v == "" or v < before) for v in self.visible], dtype=bool)
        return mask

    # ---- first-stage rankers (each returns chunk indices, best first) -------
    def _vector(self, query: str, mask: np.ndarray, want: int) -> list:
        qvec = self.embedder.encode_queries([query])[0]
        k = min(len(self.chunks), max(want * 8, 400))
        ids, _ = self.store.search(qvec, k)
        return [int(i) for i in ids if mask[i]][:want]

    def _bm25(self, query: str, mask: np.ndarray, want: int) -> list:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=float)
        scores[~mask] = -np.inf
        top = np.argsort(-scores)[:want]
        return [int(i) for i in top if scores[i] > 0]

    # ---- public API ----------------------------------------------------------
    def search(self, query: str, k: int | None = None, exclude: dict | None = None) -> list:
        cfg = self.cfg
        k = k or cfg["retrieve_chunks"]
        pool = max(k, cfg["rerank_candidates"] if self.reranker else k)
        mask = self.allowed_mask(exclude)

        if self.mode == "vector":
            ranked = [(i, None) for i in self._vector(query, mask, pool)]
        elif self.mode == "bm25":
            ranked = [(i, None) for i in self._bm25(query, mask, pool)]
        else:  # hybrid: reciprocal rank fusion of both lists
            fused = {}
            for lst in (self._vector(query, mask, pool * 2), self._bm25(query, mask, pool * 2)):
                for rank, i in enumerate(lst):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (cfg["rrf_k"] + rank + 1)
            ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:pool]

        if self.reranker and ranked:
            cand = ranked[:cfg["rerank_candidates"]]
            scores = self.reranker.score(query, [self.chunks[i]["text"] for i, _ in cand])
            reranked = sorted(zip([i for i, _ in cand], scores), key=lambda kv: -kv[1])
            ranked = reranked + ranked[cfg["rerank_candidates"]:]

        out = []
        for rank, (i, score) in enumerate(ranked[:k], 1):
            hit = dict(self.chunks[i])
            hit["rank"], hit["score"] = rank, (None if score is None else float(score))
            out.append(hit)
        return out
