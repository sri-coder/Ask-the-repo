"""Pull the worst queries from a run into a CSV you categorize BY HAND.

    python -m eval.failure_analysis --run runs/ast_minilm_hybrid.json --n 30

Open the CSV, read each question next to the gold files and what was
retrieved, and fill `failure_category`. Suggested categories:
  vague_issue                  the issue text has no usable signal
  label_noise                  the PR's files are not really where the bug lives
  gold_not_in_corpus           gold file is generated / Cython / outside the index
  code_split_badly             the right function was cut across chunks
  identifier_or_error_missed   exact name or error string not matched
  semantic_gap                 right idea, different vocabulary
  other
Then count the categories. That table (plus 2-3 concrete examples) is the
most valuable section of your README.
"""
import argparse
import csv
import json
from pathlib import Path

from rag.common import load_eval_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = json.loads(Path(args.run).read_text())
    questions = {q["id"]: q for q in load_eval_set("all")}
    worst = sorted(run["per_question"], key=lambda r: (r["rr"], r["recall"]["10"], r["id"]))[: args.n]

    out = Path(args.out or Path(args.run).with_suffix(".failures.csv"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "issue_url", "question_preview", "gold_files", "retrieved_top5",
                    "rr", "failure_category", "notes"])
        for r in worst:
            q = questions[r["id"]]
            w.writerow([r["id"], q["issue_url"], q["question"][:300].replace("\n", " "),
                        "; ".join(r["gold"]), "; ".join(r["retrieved_files"][:5]),
                        round(r["rr"], 3), "", ""])
    print(f"Wrote {out} ({len(worst)} worst queries). Fill in failure_category by hand.")


if __name__ == "__main__":
    main()
