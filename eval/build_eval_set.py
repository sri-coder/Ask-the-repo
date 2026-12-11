"""Turn raw (issue, fix-PR) pairs into a labeled retrieval eval set.

For every issue we keep:
  question        = cleaned issue title + body (what a user would ask)
  gold_files      = SOURCE files the fix PR changed (what retrieval should surface)
  reference_answer= the fix PR's title + description
  issue_created_at= used at retrieval time to prevent temporal leakage

Quality filters (every drop is counted in filter_report.json -- put those
numbers in your README, they are your "data audit"):
  - PR touches > 30 files (too broad to be a clean label)
  - no source files changed (docs/tests-only fix)
  - more than --max-src-files source files changed (noisy label)
  - issue text too short after cleaning

LEAKAGE RULE (enforce this in retrieval/, not here): when answering an eval
question, exclude the issue itself, the fix PR, and any chunk whose
created_at is >= issue_created_at.

Usage:
    python -m eval.build_eval_set
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
BLANKS = re.compile(r"\n{3,}")
NOISE = {"+1", "me too", "same here", "bump", "any update?", "any updates?"}
# scikit-learn's CI bot opens issues like "⚠️ CI failed on Linux_Nightly... ⚠️" and
# "⚠️ Nightly upload to anaconda.org failed ⚠️". They are not user questions and the
# "fix" files are incidental (found by the hand audit), so they are excluded everywhere.
AUTOMATED_TITLE = re.compile(r"^\W*⚠|\bCI failed on\b", re.IGNORECASE)


def is_automated_issue(title: str) -> bool:
    return bool(AUTOMATED_TITLE.search(title or ""))


def clean_text(text: str) -> str:
    """Strip issue-template comments and collapse whitespace."""
    text = HTML_COMMENT.sub("", text or "")
    text = text.replace("\r\n", "\n")
    return BLANKS.sub("\n\n", text).strip()


def is_source_file(path: str, prefix: str) -> bool:
    return (
        path.startswith(prefix)
        and path.endswith((".py", ".pyx"))  # .pyx = Cython, where much of sklearn's numerical core lives
        and "/tests/" not in path
        and not path.split("/")[-1].startswith("test_")
    )


def useful_comments(comments: list) -> list:
    out = []
    for c in comments:
        body = clean_text(c["body"])
        if c["is_bot"] or c["author"].endswith("[bot]"):
            continue
        if body.lower() in NOISE or len(body) < 20:
            continue
        out.append({"author": c["author"], "body": body, "created_at": c["created_at"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/prs.jsonl")
    ap.add_argument("--out-dir", default="data/eval")
    ap.add_argument("--src-prefix", default="sklearn/")
    ap.add_argument("--max-src-files", type=int, default=5)
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--test-frac", type=float, default=0.3,
                    help="Newest fraction of issues (by date) becomes the test split")
    ap.add_argument("--audit-n", type=int, default=50)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # An issue can be closed by several PRs: keep the earliest merged one.
    best = {}
    total_pairs = 0
    with open(args.raw, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for issue in rec["issues"]:
                total_pairs += 1
                prev = best.get(issue["number"])
                if prev is None or rec["pr"]["merged_at"] < prev[0]["merged_at"]:
                    best[issue["number"]] = (rec["pr"], issue)

    drops = Counter()
    rows = []
    for number, (pr, issue) in best.items():
        if is_automated_issue(issue["title"]):
            drops["automated_ci_issue"] += 1
            continue
        if pr["changed_files_count"] > 30:
            drops["pr_touches_over_30_files"] += 1
            continue
        src = [f["path"] for f in pr["files"] if is_source_file(f["path"], args.src_prefix)]
        if not src:
            drops["no_source_files_changed"] += 1
            continue
        if len(src) > args.max_src_files:
            drops[f"over_{args.max_src_files}_source_files"] += 1
            continue
        body = clean_text(issue["body"])
        question = f"{issue['title']}\n\n{body}".strip()
        if len(body) < args.min_chars:
            drops["issue_text_too_short"] += 1
            continue
        rows.append(
            {
                "id": f"issue-{number}",
                "question": question[:3000],
                "issue_number": number,
                "issue_url": issue["url"],
                "issue_created_at": issue["created_at"],
                "pr_number": pr["number"],
                "pr_url": pr["url"],
                "pr_merged_at": pr["merged_at"],
                "gold_files": sorted(set(src)),
                "reference_answer": f"{pr['title']}\n\n{clean_text(pr['body'])}"[:3000],
                "issue_discussion": useful_comments(issue["comments"]),
                "labels": issue["labels"],
            }
        )

    # Deterministic split by date: older = dev (tune on it), newest = test (touch rarely).
    rows.sort(key=lambda r: r["issue_created_at"])
    cut = int(len(rows) * (1 - args.test_frac))
    for i, r in enumerate(rows):
        r["split"] = "dev" if i < cut else "test"

    with open(out_dir / "eval_set.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "raw_issue_pr_pairs": total_pairs,
        "unique_issues": len(best),
        "kept": len(rows),
        "dropped": dict(drops),
        "split_sizes": dict(Counter(r["split"] for r in rows)),
        "gold_files_per_question": dict(sorted(Counter(len(r["gold_files"]) for r in rows).items())),
    }
    (out_dir / "filter_report.json").write_text(json.dumps(report, indent=2))

    # Hand-audit sheet: you fill in `label_ok` (y/n) for ~50 rows, then compute
    # label precision = y / total. That number goes in your README.
    audit_path = out_dir / "audit_sample.csv"
    already_labeled = False
    if audit_path.exists():  # never destroy hours of hand-labeling
        with open(audit_path, newline="", encoding="utf-8") as f:
            already_labeled = any((r.get("label_ok(y/n)") or "").strip() for r in csv.DictReader(f))
    if not already_labeled:
        random.seed(42)
        sample = random.sample(rows, min(args.audit_n, len(rows)))
        with open(audit_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "issue_url", "pr_url", "question_preview", "gold_files", "label_ok(y/n)", "notes"])
            for r in sample:
                w.writerow([r["id"], r["issue_url"], r["pr_url"],
                            r["question"][:300].replace("\n", " "), "; ".join(r["gold_files"]), "", ""])

    print(json.dumps(report, indent=2))
    print(f"\nWrote {len(rows)} questions to {out_dir/'eval_set.jsonl'}")
    if already_labeled:
        print(f"Kept your existing, already-labeled {audit_path} (NOT overwritten).")
    else:
        print(f"Audit sheet: {audit_path}")


if __name__ == "__main__":
    main()