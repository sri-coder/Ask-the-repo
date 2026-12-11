"""Answer-quality eval on a random subset: faithfulness + relevance via an
LLM judge, plus an objective check -- did the context shown to the LLM
contain a gold file at all? (If not, a wrong answer is a retrieval failure,
not a generation failure. Report both.)

    python -m eval.run_generation_eval --config configs/ast_hybrid.yaml --n 100

Judge caveat for your README: with free/local models the judge is noisy and
can be biased toward its own family's style. Say so, and spot-check ~20 by hand.
The judge reuses `judge:` from the config if present, else `llm:`.
"""
import argparse
import json
import random
import re
import time

from tqdm import tqdm

from llm.factory import get_provider
from rag.common import exclude_for, load_config, load_eval_set, runs_dir
from rag.pipeline import RAGPipeline
from retrieval.files import rank_files
from retrieval.search import Retriever

JUDGE_PROMPT = """You are grading an answer produced by a retrieval-augmented assistant.

Context passages the assistant was given:
{context}

Question:
{question}

Assistant's answer:
{answer}

Rate two things from 1 to 5:
- faithfulness: 5 = every claim is supported by the context; 1 = mostly unsupported or invented.
- relevance: 5 = directly and fully addresses the question; 1 = does not address it.
Return JSON only: {{"faithfulness": <int>, "relevance": <int>, "reason": "<one sentence>"}}"""


def parse_judge(text: str):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        f, r = int(d["faithfulness"]), int(d["relevance"])
        return {"faithfulness": min(5, max(1, f)), "relevance": min(5, max(1, r)),
                "reason": str(d.get("reason", ""))[:300]}
    except (ValueError, KeyError, TypeError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    qs = load_eval_set(args.split)
    random.Random(args.seed).shuffle(qs)
    qs = qs[: args.n]

    pipe = RAGPipeline(Retriever(cfg), get_provider(cfg["llm"]))
    judge = get_provider(cfg.get("judge") or cfg["llm"])
    print(f"[{cfg['name']}] generating with {pipe.provider.name}, judging with {judge.name}, n={len(qs)}")

    rows = []
    for q in tqdm(qs, unit="q"):
        try:
            res = pipe.ask(q["question"], exclude=exclude_for(q))
            ctx_files = rank_files(res["context_chunks"], cfg["src_prefix"], cfg["use_issue_files"])
            ctx_text = "\n\n".join(f"[{s['n']}] ({s['label']}) " + c["text"][:700]
                                   for s, c in zip(res["sources"], res["context_chunks"]))
            jr = judge.generate(JUDGE_PROMPT.format(context=ctx_text, question=q["question"][:1500],
                                                    answer=res["answer"]), max_tokens=200)
            rows.append({"id": q["id"], "answer": res["answer"],
                         "context_has_gold_file": bool(set(ctx_files) & set(q["gold_files"])),
                         "judge": parse_judge(jr.text), "judge_raw": jr.text[:300],
                         "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                         "llm_ms": res["llm_ms"], "retrieval_ms": res["retrieval_ms"]})
        except Exception as exc:  # keep going; free tiers fail sometimes
            rows.append({"id": q["id"], "error": str(exc)[:300]})

    ok = [r for r in rows if "error" not in r]
    scored = [r for r in ok if r["judge"]]
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    summary = {
        "n_requested": len(qs), "n_answered": len(ok), "n_judged": len(scored),
        "faithfulness": mean([r["judge"]["faithfulness"] for r in scored]),
        "relevance": mean([r["judge"]["relevance"] for r in scored]),
        "context_has_gold_file": mean([float(r["context_has_gold_file"]) for r in ok]),
        "mean_llm_ms": mean([r["llm_ms"] for r in ok]),
        "mean_prompt_tokens": mean([r["prompt_tokens"] for r in ok]),
        "mean_completion_tokens": mean([r["completion_tokens"] for r in ok]),
    }
    out = runs_dir() / f"{cfg['name']}__gen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": cfg, "summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")

    if args.wandb:
        import wandb

        wandb.init(project="ask-the-repo", name=cfg["name"] + "__gen", config=cfg)
        wandb.log({k: v for k, v in summary.items() if v is not None})
        wandb.finish()


if __name__ == "__main__":
    main()
