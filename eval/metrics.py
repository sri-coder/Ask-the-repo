"""Retrieval metrics at the FILE level.

gold   = files the fix PR changed (the label)
ranked = files the system surfaced, best first
"""
KS = (1, 3, 5, 10)


def recall_at_k(gold: list, ranked: list, k: int) -> float:
    return len(set(gold) & set(ranked[:k])) / len(gold) if gold else 0.0


def hit_at_k(gold: list, ranked: list, k: int) -> float:
    return 1.0 if set(gold) & set(ranked[:k]) else 0.0


def reciprocal_rank(gold: list, ranked: list) -> float:
    for i, path in enumerate(ranked, 1):
        if path in gold:
            return 1.0 / i
    return 0.0


def aggregate(per_question: list, ks=KS) -> dict:
    n = len(per_question)
    if n == 0:
        return {}
    out = {"mrr": sum(q["rr"] for q in per_question) / n}
    for k in ks:
        out[f"recall@{k}"] = sum(q["recall"][str(k)] for q in per_question) / n
        out[f"hit@{k}"] = sum(q["hit"][str(k)] for q in per_question) / n
    out["ms_per_query"] = sum(q["ms"] for q in per_question) / n
    return {k: round(v, 4) for k, v in out.items()}
