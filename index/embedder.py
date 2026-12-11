"""Embedding models. All vectors are L2-normalized float32, so inner product
equals cosine similarity.

`debug:hash` is an offline bag-of-tokens embedder with zero downloads. It is
for tests and for checking the pipeline wiring. Do NOT report its numbers.
"""
import zlib

import numpy as np

from retrieval.tokenize import tokenize

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class HashEmbedder:
    name = "debug:hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                h = zlib.crc32(tok.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def encode_docs(self, texts, batch_size=64, show_progress=False):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, max_seq_length: int = 512):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.name = model_name
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        if (self.model.max_seq_length or 0) > max_seq_length or not self.model.max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def encode_docs(self, texts, batch_size=64, show_progress=True):
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=show_progress, convert_to_numpy=True,
        ).astype(np.float32)

    def encode_queries(self, texts):
        texts = [self.query_prefix + t for t in texts]
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        ).astype(np.float32)


def load_embedder(name: str):
    if name.startswith("debug:hash"):
        return HashEmbedder()
    return SentenceTransformerEmbedder(name)
