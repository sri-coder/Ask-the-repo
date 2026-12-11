"""Vector stores behind one tiny interface: search(query_vec, k) -> (ids, scores).

FAISS (flat inner product) is exact and fast enough for ~1M chunks; use it for
the main experiments. Qdrant is provided as a second, production-style store:
local on-disk mode by default, or a server if QDRANT_URL is set (e.g. the
Docker image `qdrant/qdrant`). Qdrant's local mode is documented as meant for
small collections, so benchmark with FAISS and demo with either.
"""
import os

import numpy as np

COLLECTION = "chunks"


class FaissStore:
    def __init__(self, vectors: np.ndarray):
        import faiss

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, qvec: np.ndarray, k: int):
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(qvec[None, :].astype(np.float32), k)
        keep = ids[0] >= 0
        return ids[0][keep], scores[0][keep]


def _qdrant_client(path):
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL")
    return QdrantClient(url=url) if url else QdrantClient(path=str(path))


class QdrantStore:
    def __init__(self, path):
        self.client = _qdrant_client(path)

    @staticmethod
    def build(path, vectors: np.ndarray, batch: int = 512) -> None:
        from qdrant_client import models

        client = _qdrant_client(path)
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        for i in range(0, len(vectors), batch):
            j = min(i + batch, len(vectors))
            client.upsert(COLLECTION, points=models.Batch(
                ids=list(range(i, j)), vectors=vectors[i:j].astype(np.float32).tolist()))
        client.close()

    def search(self, qvec: np.ndarray, k: int):
        pts = self.client.query_points(COLLECTION, query=qvec.astype(np.float32).tolist(), limit=k).points
        return np.array([p.id for p in pts], dtype=np.int64), np.array([p.score for p in pts], dtype=np.float32)
