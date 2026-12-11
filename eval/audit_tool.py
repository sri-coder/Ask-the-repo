"""Interactive label audit. For each sampled eval question it shows the issue,
the fix PR, and the files the PR changed (the label), and asks you to judge it.

    python -m eval.audit_tool              # label rows; saves after EVERY answer, so you can quit anytime
    python -m eval.audit_tool --summary    # label precision + 95% confidence interval
    python -m eval.audit_tool --redo       # re-label rows you already answered

Answers:  y = yes, the bug lives in (or very near) the gold file(s)
          p = partly: some gold files are right, some are incidental
          n = no: the PR touched those files for some other reason
          u = unsure (excluded from precision; report the count)
          s = skip for now      q = quit and save

Judge the LABEL, not the question. A vague issue with a correct fix file is still "y".
Do NOT re-run eval.build_eval_set while labeling: it regenerates this CSV.
"""
import argparse
import csv
import os
import sys
import textwrap
from pathlib import Path

from rag.common import data_dir, load_eval_set

LABEL_COL = "label_ok(y/n)"
VALID = {"y", "p", "n", "u"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (centre - margin) / denom, (centre + margin) / denom


def read_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_rows(path: Path, fields, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    try:
        os.replace(tmp, path)
    except PermissionError:
        sys.exit(f"Cannot write {path}. Close it if it is open in Excel, then run again "
                 "(your last answer was NOT saved).")


def summary(rows) -> None:
    labels = [(r.get(LABEL_COL) or "").strip().lower() for r in rows]
    c = {k: labels.count(k) for k in VALID}
    pending = sum(1 for x in labels if x not in VALID)
    judged = c["y"] + c["p"] + c["n"]
    print(f"rows: {len(rows)} | yes {c['y']} | partly {c['p']} | no {c['n']} | unsure {c['u']} | not labeled {pending}")
    if judged == 0:
        print("Nothing judged yet.")
        return
    for name, k in (("strict  (yes only)", c["y"]), ("lenient (yes + partly)", c["y"] + c["p"])):
        lo, hi = wilson(k, judged)
        print(f"label precision, {name}: {k}/{judged} = {k / judged:.0%}   95% CI {lo:.0%}-{hi:.0%}")
    if pending:
        print(f"({pending} rows still unlabeled; the interval narrows as you label more)")


def show(i: int, total: int, left: int, row: dict, q: dict) -> None:
    title, _, body = q["question"].partition("\n\n")
    ref_title, _, ref_body = q["reference_answer"].partition("\n\n")
    wrap = lambda t, n: textwrap.fill(" ".join(t.split())[:n], width=100)
    print("\n" + "=" * 100)
    print(f"Row {i} of {total}  ({left} unlabeled)   {q['id']}")
    print("=" * 100)
    print(f"ISSUE: {title}\n{wrap(body, 900)}")
    print(f"\nFIX PR #{q['pr_number']}: {ref_title}\n{wrap(ref_body, 500)}")
    print("\nFILES THE FIX CHANGED  <-- the label you are judging")
    for g in q["gold_files"]:
        print(f"   - {g}")
    print(f"\nLinks if you need more:\n   {q['issue_url']}\n   {q['pr_url']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # odd characters in issues must not crash a Windows console

    path = Path(args.csv) if args.csv else data_dir() / "eval" / "audit_sample.csv"
    fields, rows = read_rows(path)
    if "notes" not in fields:
        fields.append("notes")
    if args.summary:
        summary(rows)
        return

    questions = {q["id"]: q for q in load_eval_set("all")}
    todo = [i for i, r in enumerate(rows)
            if args.redo or (r.get(LABEL_COL) or "").strip().lower() not in VALID]
    print(f"{len(todo)} rows to label. Type y / p / n / u, s to skip, q to quit. Progress saves after every answer.")

    for count, i in enumerate(todo):
        row = rows[i]
        show(i + 1, len(rows), len(todo) - count, row, questions[row["id"]])
        while True:
            ans = input("\nIs the bug really in/near those files?  [y]es  [p]artly  [n]o  [u]nsure  [s]kip  [q]uit > ").strip().lower()
            if ans in VALID | {"s", "q"}:
                break
            print("Please type y, p, n, u, s or q.")
        if ans == "q":
            break
        if ans == "s":
            continue
        row[LABEL_COL] = ans
        if ans in ("n", "p"):
            row["notes"] = input("Why? (short note, Enter to skip) > ").strip()
        write_rows(path, fields, rows)

    print()
    summary(rows)


if __name__ == "__main__":
    main()