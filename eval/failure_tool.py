"""Interactive failure analysis: WHERE and WHY does retrieval miss?

    python -m eval.failure_tool --run runs/ast_minilm_hybrid.json --n 20     # label a random sample of failures
    python -m eval.failure_tool --run runs/ast_minilm_hybrid.json --summary  # counts + a table for your README

A "failure" = none of the gold files appeared in the top 5 retrieved files
(hit@5 = 0). Use a DEV run, so you are not studying the test set.
The sample is random but fixed (seed 42), and your answers save after each row,
so you can quit with q and resume later.

Categories (pick the best fit):
  v  vague issue: little to match on (no class/function/file names)
  l  label looks off: the gold files don't seem related to the issue
  s  shared helper code: the fix was in a common utility/base file the issue never names
  m  missed a named thing: the issue clearly names a class/function, yet other files were retrieved
  o  other / unsure
"""
import argparse
import csv
import os
import random
import sys
import textwrap
from pathlib import Path

import json

from rag.common import load_eval_set

CATS = {
    "v": "vague issue (little to match on)",
    "l": "label looks off (gold files unrelated)",
    "s": "fix in shared helper code the issue never names",
    "m": "issue names a class/function but wrong files retrieved",
    "o": "other / unsure",
}
FIELDS = ["id", "issue_url", "gold_files", "retrieved_top5", "gold_rank_in_top10", "category", "notes"]


def write_rows(path: Path, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    try:
        os.replace(tmp, path)
    except PermissionError:
        sys.exit(f"Cannot write {path}. Close it if it is open in Excel, then run again.")


def summary(run: dict, rows: list) -> None:
    pq = run["per_question"]
    n_fail = sum(1 for q in pq if q["hit"]["5"] == 0)
    print(f"Run: {run['config']['name']} (split={run['split']}) | failures (no gold file in top 5): "
          f"{n_fail} of {len(pq)} questions = {n_fail / len(pq):.0%}")
    done = [r for r in rows if r["category"] in CATS]
    if not done:
        print("No failures labeled yet.")
        return
    print(f"\nCategories over {len(done)} labeled failures:\n")
    print("| Failure category | Count | Share |\n|---|---|---|")
    for key, label in CATS.items():
        c = sum(1 for r in done if r["category"] == key)
        if c:
            print(f"| {label} | {c} | {c / len(done):.0%} |")
    print("\nExample notes you wrote:")
    for r in [r for r in done if r["notes"]][:6]:
        print(f"  - {r['id']} [{r['category']}]: {r['notes']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    run = json.loads(Path(args.run).read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in load_eval_set("all")}
    path = Path(args.run).with_suffix(".failure_audit.csv")

    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        fails = sorted((q for q in run["per_question"] if q["hit"]["5"] == 0), key=lambda q: q["id"])
        random.Random(42).shuffle(fails)
        rows = []
        for q in fails[: args.n]:
            ranks = [i + 1 for i, p in enumerate(q["retrieved_files"][:10]) if p in q["gold"]]
            rows.append({"id": q["id"], "issue_url": questions[q["id"]]["issue_url"],
                         "gold_files": "; ".join(q["gold"]), "retrieved_top5": "; ".join(q["retrieved_files"][:5]),
                         "gold_rank_in_top10": str(ranks[0]) if ranks else "not in top 10",
                         "category": "", "notes": ""})
        write_rows(path, rows)

    if args.summary:
        summary(run, rows)
        return

    todo = [r for r in rows if r["category"] not in CATS]
    print(f"{len(todo)} failures to label. Progress saves after every answer; type q to quit and resume later.")
    for count, row in enumerate(todo):
        q = questions[row["id"]]
        title, _, body = q["question"].partition("\n\n")
        print("\n" + "=" * 100)
        print(f"Failure {count + 1} of {len(todo)}   {row['id']}   (correct file found at: {row['gold_rank_in_top10']})")
        print("=" * 100)
        print(f"ISSUE: {title}\n{textwrap.fill(' '.join(body.split())[:700], width=100)}")
        print("\nCORRECT FILES (what the fix changed):")
        for g in row["gold_files"].split("; "):
            print(f"   + {g}")
        print("\nWHAT THE SYSTEM RETURNED FIRST:")
        for p in row["retrieved_top5"].split("; "):
            print(f"   - {p}")
        print(f"\nLink: {row['issue_url']}")
        while True:
            print("\n  v = vague issue     l = label looks off     s = shared helper code")
            print("  m = names a thing but missed     o = other/unsure     x = skip     q = quit")
            ans = input("Why did it fail? > ").strip().lower()
            if ans in CATS or ans in ("x", "q"):
                break
            print("Please type v, l, s, m, o, x or q.")
        if ans == "q":
            break
        if ans == "x":
            continue
        row["category"] = ans
        row["notes"] = input("Short note (Enter to skip) > ").strip()
        write_rows(path, rows)
    print()
    summary(run, rows)


if __name__ == "__main__":
    main()