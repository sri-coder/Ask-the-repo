"""Rerankers. A cross-encoder reads (query, passage) together, so it is far
more precise than embedding similarity but too slow to run on the whole
corpus. We only rescore the top `rerank_candidates` from first-stage retrieval.
"""
from retrieval.tokenize import tokenize

MAX_PASSAGE_CHARS = 1500


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # lazy: heavy import

        self.model = CrossEncoder(model_name, max_length=512)

    def score(self, query: str, texts: list) -> list:
        pairs = [(query, t[:MAX_PASSAGE_CHARS]) for t in texts]
        return [float(s) for s in self.model.predict(pairs, show_progress_bar=False)]


class OverlapReranker:
    """Offline debug reranker (token overlap). For tests only."""

    def score(self, query: str, texts: list) -> list:
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) / (1 + len(set(tokenize(t))) ** 0.5) for t in texts]


def load_reranker(name):
    if not name:
        return None
    if name.startswith("debug:"):
        return OverlapReranker()
    return CrossEncoderReranker(name)
