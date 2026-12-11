"""Score a config on the eval set: recall@k, hit@k, MRR (file level).

    python -m eval.run_retrieval_eval --config configs/ast_hybrid.yaml --split dev
    python -m eval.run_retrieval_eval --config configs/ast_hybrid.yaml --split test --wandb

Results go to runs/<config name>.json (per-question detail included, so you
can do failure analysis). Tune on `dev`; run `test` once at the very end.
"""
import argparse
import json
import time

from tqdm import tqdm

from eval.metrics import KS, aggregate, hit_at_k, recall_at_k, reciprocal_rank
from rag.common import exclude_for, load_config, load_eval_set, runs_dir
from retrieval.files import rank_files
from retrieval.search import Retriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    args = ap.parse_args()

    cfg = load_config(args.config)
    questions = load_eval_set(args.split, args.limit)
    print(f"[{cfg['name']}] {len(questions)} questions, split={args.split}")
    retriever = Retriever(cfg)

    per_q = []
    for q in tqdm(questions, unit="q"):
        t0 = time.perf_counter()
        hits = retriever.search(q["question"][: cfg["query_max_chars"]], exclude=exclude_for(q))
        ms = (time.perf_counter() - t0) * 1000
        files = rank_files(hits, cfg["src_prefix"], cfg["use_issue_files"])
        gold = q["gold_files"]
        per_q.append({
            "id": q["id"], "gold": gold, "retrieved_files": files[:10],
            "rr": reciprocal_rank(gold, files),
            "recall": {str(k): recall_at_k(gold, files, k) for k in KS},
            "hit": {str(k): hit_at_k(gold, files, k) for k in KS},
            "ms": ms,
        })

    metrics = aggregate(per_q)
    # Test-split results get their own file so they never overwrite the dev results.
    out = runs_dir() / f"{cfg['name']}{'__test' if args.split == 'test' else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg, "split": args.split, "n": len(per_q),
                               "metrics": metrics, "per_question": per_q}, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved {out}")

    if args.wandb:
        import wandb

        wandb.init(project="ask-the-repo", name=cfg["name"], config=cfg)
        wandb.log({**metrics, "split": args.split, "n": len(per_q)})
        wandb.finish()


if __name__ == "__main__":
    main()