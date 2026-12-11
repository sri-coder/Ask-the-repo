"""Print every retrieval run as a markdown table (paste it into your README).

    python -m eval.compare_runs
"""
import json

from rag.common import runs_dir


def main() -> None:
    rows = []
    for p in sorted(runs_dir().glob("*.json")):
        if p.name.endswith("__gen.json"):
            continue
        d = json.loads(p.read_text())
        c, m = d["config"], d["metrics"]
        rows.append((m.get("mrr", 0), [
            c["name"], c["chunking"], c["embedding_model"].split("/")[-1] if c["retrieval"] != "bm25" else "-",
            c["retrieval"], (c.get("reranker") or "-").split("/")[-1], d["split"], str(d["n"]),
            f"{m['recall@1']:.3f}", f"{m['recall@5']:.3f}", f"{m['recall@10']:.3f}",
            f"{m['mrr']:.3f}", f"{m['ms_per_query']:.0f}"]))
    head = ["run", "chunking", "embedding", "retrieval", "reranker", "split", "n",
            "R@1", "R@5", "R@10", "MRR", "ms/q"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" for _ in head) + "|")
    for _, r in sorted(rows, key=lambda x: -x[0]):
        print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
