"""Embed the corpus and save the vectors for a config.

    python -m index.build_index --config configs/ast_vector.yaml

Embedding ~100k+ chunks on a laptop CPU is slow. Run this step on a free Colab
or Kaggle GPU, then download data/index/<name>/ and put it in your local
data/index/. (BM25-only configs need no index at all.)
"""
import argparse
import json
import time

import numpy as np

from index.embedder import load_embedder
from index.stores import QdrantStore
from rag.common import corpus_path, index_dir, load_config, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = index_dir(cfg)
    want_qdrant = cfg["vector_store"] == "qdrant"
    if (out / "embeddings.npy").exists() and not args.force:
        if want_qdrant and not (out / "qdrant").exists():  # vectors exist, only the store is missing
            QdrantStore.build(out / "qdrant", np.load(out / "embeddings.npy"))
            print(f"Built Qdrant store from existing vectors in {out}")
        else:
            print(f"Index already exists at {out} (use --force to rebuild)")
        return

    chunks = read_jsonl(corpus_path(cfg))
    print(f"Embedding {len(chunks)} chunks with {cfg['embedding_model']} ...")
    embedder = load_embedder(cfg["embedding_model"])
    t0 = time.time()
    vecs = embedder.encode_docs([c["text"] for c in chunks], batch_size=args.batch_size)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vecs)
    if cfg["vector_store"] == "qdrant":
        QdrantStore.build(out / "qdrant", vecs)
    (out / "meta.json").write_text(json.dumps({
        "embedding_model": cfg["embedding_model"], "chunking": cfg["chunking"],
        "n_chunks": len(chunks), "dim": int(vecs.shape[1]),
        "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"Saved {vecs.shape} to {out}")


if __name__ == "__main__":
    main()
