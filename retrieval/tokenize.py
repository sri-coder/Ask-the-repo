"""Code-aware tokenizer used by BM25 and by the offline debug embedder.

`LogisticRegression` becomes ["logisticregression", "logistic", "regression"]
and `check_array` becomes ["check_array", "check", "array"], so a query that
says "logistic regression" still matches the class name, and an exact
identifier match still scores highest.
"""
import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")


def tokenize(text: str) -> list:
    out = []
    for word in _WORD.findall(text):
        out.append(word.lower())
        parts = _CAMEL.sub(r"\1 \2", word).replace("_", " ").lower().split()
        if len(parts) > 1:
            out.extend(parts)
    return out
