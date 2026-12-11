"""Build the retrieval corpus: code + docs from a local clone, plus issues,
issue comments and PRs from data/raw/prs.jsonl.

Every chunk carries `visible_from`: the moment its content became public.
  - code / docs : "" (always visible -- see LIMITATIONS in README)
  - issue + its comments : the issue's closed_at (the resolution is known)
  - PR : its merged_at
At query time, chunks with visible_from >= the question's creation date are
dropped. That is the temporal-leakage guard.

`doc/whats_new/` is excluded on purpose: changelog entries literally describe
the fixes the eval questions ask about.

Usage:
    git clone https://github.com/scikit-learn/scikit-learn ../scikit-learn
    python -m ingest.build_corpus --repo-dir ../scikit-learn --chunking ast
    python -m ingest.build_corpus --repo-dir ../scikit-learn --chunking fixed
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from eval.build_eval_set import clean_text, is_automated_issue, is_source_file, useful_comments
from ingest.chunking import chunk_code_ast, chunk_docs, chunk_fixed
from rag.common import data_dir, write_jsonl

MAX_FILE_BYTES = 300_000
MAX_VOTE_FILES = 8  # a past issue/PR may vote for at most this many files


def iter_repo_files(repo: Path, src_prefix: str, doc_dir: str):
    src_root = repo / src_prefix
    # .pyx (Cython) files are not valid Python, so chunk_code_ast falls back to fixed-size chunks for them
    for p in sorted(list(src_root.rglob("*.py")) + list(src_root.rglob("*.pyx"))):
        rel = p.relative_to(repo).as_posix()
        if "/tests/" in rel or p.name.startswith("test_") or "/externals/" in rel:
            continue
        yield "code", rel, p
    doc_root = repo / doc_dir
    if doc_root.exists():
        for p in sorted(doc_root.rglob("*.rst")):
            rel = p.relative_to(repo).as_posix()
            if any(skip in rel for skip in ("whats_new", "auto_examples", "_build")):
                continue
            yield "doc", rel, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", required=True, help="Local clone of the repository")
    ap.add_argument("--raw", default=None, help="prs.jsonl (default: <data>/raw/prs.jsonl)")
    ap.add_argument("--chunking", choices=["ast", "fixed"], default="ast")
    ap.add_argument("--src-prefix", default="sklearn/")
    ap.add_argument("--doc-dir", default="doc")
    ap.add_argument("--no-history", action="store_true", help="Skip issues/PRs (code+docs only)")
    args = ap.parse_args()

    repo = Path(args.repo_dir)
    raw = Path(args.raw) if args.raw else data_dir() / "raw" / "prs.jsonl"
    chunks = []

    def add(kind, text, path=None, symbol=None, visible_from="",
            issue_number=None, pr_number=None, fix_files=None):
        chunks.append({
            "chunk_id": f"c{len(chunks):07d}", "kind": kind, "text": text,
            "path": path, "symbol": symbol, "visible_from": visible_from,
            "issue_number": issue_number, "pr_number": pr_number,
            "fix_files": fix_files or [],
        })

    files = list(iter_repo_files(repo, args.src_prefix, args.doc_dir))
    for kind, rel, p in tqdm(files, desc="code+docs", unit="file"):
        if p.stat().st_size > MAX_FILE_BYTES:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if kind == "code":
            pieces = chunk_code_ast(text) if args.chunking == "ast" else chunk_fixed(text)
            for c in pieces:
                head = f"# file: {rel}\n" + (f"# symbol: {c['symbol']}\n" if c["symbol"] else "")
                add("code", head + c["text"], path=rel, symbol=c["symbol"])
        else:
            pieces = chunk_docs(rel, text) if args.chunking == "ast" else chunk_fixed(text)
            for c in pieces:
                head = f"# doc: {rel}\n" + (f"# section: {c['symbol']}\n" if c["symbol"] else "")
                add("doc", head + c["text"], path=rel, symbol=c["symbol"])

    if not args.no_history and raw.exists():
        seen_pr, seen_issue = set(), set()
        with open(raw, encoding="utf-8") as f:
            for line in tqdm(f, desc="issues+PRs", unit="PR"):
                rec = json.loads(line)
                rec["issues"] = [i for i in rec["issues"] if not is_automated_issue(i["title"])]
                if not rec["issues"]:
                    continue  # this PR only fixed bot-generated CI-failure issues: pure noise
                pr = rec["pr"]
                fix = [x["path"] for x in pr["files"] if is_source_file(x["path"], args.src_prefix)]
                # Sprawling PRs (refactors, renames) make useless "this issue lives in
                # file X" evidence: they get indexed as text but cast no file votes.
                vote = fix if (pr["changed_files_count"] <= 30 and len(fix) <= MAX_VOTE_FILES) else []
                if pr["number"] not in seen_pr:
                    seen_pr.add(pr["number"])
                    text = (f"PR #{pr['number']}: {pr['title']}\n\n{clean_text(pr['body'])}"[:3000]
                            + "\n\nFiles changed: " + ", ".join(fix[:MAX_VOTE_FILES]))
                    add("pr", text, visible_from=pr["merged_at"], pr_number=pr["number"], fix_files=vote)
                for iss in rec["issues"]:
                    if iss["number"] in seen_issue:
                        continue
                    seen_issue.add(iss["number"])
                    vis = iss["closed_at"] or pr["merged_at"]
                    kw = dict(visible_from=vis, issue_number=iss["number"],
                              pr_number=pr["number"], fix_files=vote)
                    add("issue", f"Issue #{iss['number']}: {iss['title']}\n\n{clean_text(iss['body'])}"[:3000], **kw)
                    for c in useful_comments(iss["comments"]):
                        add("issue_comment",
                            f"Comment on issue #{iss['number']} by {c['author']}:\n{c['body']}"[:2000], **kw)
    elif not args.no_history:
        print(f"WARNING: {raw} not found, building code+docs only")

    out = data_dir() / "corpus" / args.chunking / "chunks.jsonl"
    write_jsonl(out, chunks)
    manifest = {"chunking": args.chunking, "total": len(chunks), "by_kind": dict(Counter(c["kind"] for c in chunks))}
    (out.parent / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()