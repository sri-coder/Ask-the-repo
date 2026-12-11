"""Fetch merged PRs, the issues they close, and the files they change.

Why PRs first (not issues first)? GitHub's GraphQL API exposes
`closingIssuesReferences` on a PR, so ONE request returns a page of PRs
together with the issues they fixed and the files they touched. Going
issue-first would need one extra request per issue. This is what makes the
whole eval set cheap to build, and it costs nothing (GitHub token is free).

Output: data/raw/prs.jsonl, one JSON object per PR that closes >= 1 issue.
The script is resumable: re-run it and it continues from the saved cursor.

Usage:
    python -m ingest.fetch_github --max-prs 300      # smoke test first
    python -m ingest.fetch_github --max-prs 6000     # full run (resumable)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

API = "https://api.github.com/graphql"

QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  rateLimit { cost remaining resetAt }
  repository(owner: $owner, name: $name) {
    pullRequests(states: MERGED, first: $pageSize, after: $cursor,
                 orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title body url createdAt mergedAt changedFiles
        files(first: 30) { nodes { path additions deletions changeType } }
        closingIssuesReferences(first: 5) {
          nodes {
            number title body url createdAt closedAt
            labels(first: 10) { nodes { name } }
            comments(first: 15) {
              nodes { author { login __typename } body createdAt }
            }
          }
        }
      }
    }
  }
}
"""


def sleep_until(reset_at: str) -> None:
    reset = datetime.fromisoformat(reset_at.replace("Z", "+00:00"))
    wait = max(0.0, (reset - datetime.now(timezone.utc)).total_seconds()) + 5
    print(f"\nRate limit nearly exhausted; sleeping {wait/60:.1f} min until reset.")
    time.sleep(wait)


def gql(session: requests.Session, variables: dict, retries: int = 6) -> dict:
    """POST one GraphQL query with retry/backoff for transient failures."""
    for attempt in range(retries):
        backoff = 5 * 2 ** attempt
        try:
            resp = session.post(
                API, json={"query": QUERY, "variables": variables}, timeout=90
            )
        except requests.RequestException as exc:
            print(f"\nNetwork error ({exc}); retrying in {backoff}s")
            time.sleep(backoff)
            continue

        if resp.status_code == 401:
            sys.exit("GitHub rejected the token (401). Check GITHUB_TOKEN in .env")
        if resp.status_code in (403, 429):  # secondary rate limit / abuse guard
            wait = int(resp.headers.get("Retry-After", backoff))
            print(f"\nRate limited ({resp.status_code}); waiting {wait}s")
            time.sleep(wait)
            continue
        if resp.status_code >= 500:
            print(f"\nServer error {resp.status_code}; retrying in {backoff}s")
            time.sleep(backoff)
            continue

        resp.raise_for_status()
        payload = resp.json()
        if payload.get("data") is None:
            raise RuntimeError(f"GraphQL error: {payload.get('errors')}")
        return payload
    raise RuntimeError("Gave up after repeated failures")


def normalize(pr: dict) -> dict:
    """Flatten GraphQL's nodes/edges nesting into plain lists."""
    issues = []
    for iss in pr["closingIssuesReferences"]["nodes"]:
        issues.append(
            {
                "number": iss["number"],
                "title": iss["title"],
                "body": iss["body"] or "",
                "url": iss["url"],
                "created_at": iss["createdAt"],
                "closed_at": iss["closedAt"],
                "labels": [l["name"] for l in iss["labels"]["nodes"]],
                "comments": [
                    {
                        "author": (c["author"] or {}).get("login", "ghost"),
                        "is_bot": (c["author"] or {}).get("__typename") == "Bot",
                        "body": c["body"] or "",
                        "created_at": c["createdAt"],
                    }
                    for c in iss["comments"]["nodes"]
                ],
            }
        )
    return {
        "pr": {
            "number": pr["number"],
            "title": pr["title"],
            "body": pr["body"] or "",
            "url": pr["url"],
            "created_at": pr["createdAt"],
            "merged_at": pr["mergedAt"],
            "changed_files_count": pr["changedFiles"],
            "files": [
                {
                    "path": f["path"],
                    "additions": f["additions"],
                    "deletions": f["deletions"],
                    "change_type": f["changeType"],
                }
                for f in pr["files"]["nodes"]
            ],
        },
        "issues": issues,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default="scikit-learn/scikit-learn")
    ap.add_argument("--max-prs", type=int, default=300,
                    help="Stop after scanning this many merged PRs (total, across resumes)")
    ap.add_argument("--page-size", type=int, default=25)
    ap.add_argument("--out-dir", default="data/raw")
    args = ap.parse_args()

    load_dotenv()
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        sys.exit("Set GITHUB_TOKEN in .env first (see .env.example). GraphQL needs a token.")

    owner, name = args.repo.split("/")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path, state_path = out_dir / "prs.jsonl", out_dir / "state.json"

    state = {"cursor": None, "scanned": 0, "kept": 0}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"Resuming: {state['scanned']} PRs scanned, {state['kept']} kept so far")

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})

    bar = tqdm(total=args.max_prs, initial=state["scanned"], unit="PR")
    with out_path.open("a", encoding="utf-8") as out:
        while state["scanned"] < args.max_prs:
            payload = gql(
                session,
                {"owner": owner, "name": name,
                 "cursor": state["cursor"], "pageSize": args.page_size},
            )
            conn = payload["data"]["repository"]["pullRequests"]

            for pr in conn["nodes"]:
                state["scanned"] += 1
                if pr["closingIssuesReferences"]["nodes"]:  # only PRs that fix issues
                    out.write(json.dumps(normalize(pr), ensure_ascii=False) + "\n")
                    state["kept"] += 1
            out.flush()

            state["cursor"] = conn["pageInfo"]["endCursor"]
            state_path.write_text(json.dumps(state))  # save progress every page
            bar.update(len(conn["nodes"]))
            bar.set_postfix(kept=state["kept"])

            if not conn["pageInfo"]["hasNextPage"]:
                print("\nReached the oldest PR.")
                break

            rl = payload["data"]["rateLimit"]
            if rl["remaining"] < rl["cost"] * 3:
                sleep_until(rl["resetAt"])
    bar.close()
    print(f"Done. Scanned {state['scanned']} PRs, kept {state['kept']} -> {out_path}")


if __name__ == "__main__":
    main()
