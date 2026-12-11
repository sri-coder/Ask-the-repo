"""Is config B really better than config A, or is the gap just noise?

    python -m eval.significance runs/baseline_fixed_minilm_vector.json runs/ast_minilm_vector.json

Both runs must be on the same split. For each metric it resamples the eval
questions 10,000 times (paired bootstrap) and prints the difference B - A with
a 95% confidence interval. If the interval excludes 0 the difference is
distinguishable from noise; if it includes 0, do not claim B is better.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_METRICS = ["mrr", "recall@1", "hit@1", "recall@5", "hit@5", "recall@10", "hit@10"]


def per_question(run: dict) -> dict:
    out = {}
    for q in run["per_question"]:
        row = {"mrr": q["rr"]}
        for k, v in q["recall"].items():
            row[f"recall@{k}"] = v
        for k, v in q["hit"].items():
            row[f"hit@{k}"] = v
        out[q["id"]] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a", help="baseline run json")
    ap.add_argument("run_b", help="candidate run json")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ra, rb = (json.loads(Path(p).read_text()) for p in (args.run_a, args.run_b))
    if ra.get("split") != rb.get("split"):
        print(f"WARNING: different splits ({ra.get('split')} vs {rb.get('split')}); comparison is not valid.")
    A, B = per_question(ra), per_question(rb)
    ids = sorted(set(A) & set(B))
    if len(ids) != len(A) or len(ids) != len(B):
        print(f"WARNING: only {len(ids)} questions are in both runs (A has {len(A)}, B has {len(B)}).")
    n = len(ids)
    print(f"A = {ra['config']['name']}\nB = {rb['config']['name']}\n{n} paired questions, "
          f"{args.n_boot} bootstrap resamples\n")

    idx = np.random.default_rng(args.seed).integers(0, n, size=(args.n_boot, n))
    print(f"{'metric':<11}{'A':>8}{'B':>8}{'B - A':>9}   {'95% CI of B - A':<20}verdict")
    for m in args.metrics.split(","):
        x = np.array([A[i][m] for i in ids])
        y = np.array([B[i][m] for i in ids])
        d = y - x
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        if lo > 0:
            verdict = "B better (clear)"
        elif hi < 0:
            verdict = "B worse (clear)"
        else:
            verdict = "not distinguishable from noise"
        print(f"{m:<11}{x.mean():>8.3f}{y.mean():>8.3f}{d.mean():>+9.3f}   [{lo:+.3f}, {hi:+.3f}]".ljust(62) + verdict)


if __name__ == "__main__":
    main()