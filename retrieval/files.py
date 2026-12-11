"""Turn ranked chunks into a ranked list of source FILES, which is what the
eval set labels (the files the fix PR changed).

A code chunk votes for its own file. If `use_issue_files` is on, a past issue,
issue comment or PR votes for the files that fixed it -- this is how
"has this bug been reported before?" turns into "look in this file".
Files are ordered by first appearance (best rank wins). Docs never count.
"""


def rank_files(hits: list, src_prefix: str, use_issue_files: bool = True) -> list:
    seen, ordered = set(), []

    def add(path):
        if path and path.startswith(src_prefix) and path not in seen:
            seen.add(path)
            ordered.append(path)

    for h in hits:
        if h["kind"] == "code":
            add(h["path"])
        elif use_issue_files and h["kind"] in ("issue", "issue_comment", "pr"):
            for p in h.get("fix_files", []):
                add(p)
    return ordered
