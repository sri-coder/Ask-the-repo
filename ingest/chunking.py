"""Chunkers. The point of the project's first experiment: does splitting code
at function/class boundaries (AST) beat naive fixed-size windows?

Each chunker returns dicts: {"symbol": str | None, "text": str}.
"""
import ast
import re

MAX_CHARS = 2400  # ~600 tokens; oversized functions are split further


def split_long(text: str, max_chars: int = MAX_CHARS, overlap: int = 200) -> list:
    if len(text) <= max_chars:
        return [text]
    out, i = [], 0
    while True:
        out.append(text[i:i + max_chars])
        if i + max_chars >= len(text):
            break
        i += max_chars - overlap
    return out


def chunk_fixed(text: str, size_chars: int = 2048, overlap: int = 256) -> list:
    """Deliberately naive baseline (~512 tokens, blind to code structure)."""
    return [{"symbol": None, "text": t} for t in split_long(text, size_chars, overlap) if t.strip()]


def chunk_code_ast(source: str) -> list:
    """One chunk per top-level function, per method, and per class header
    (docstring + attributes). Leftover module-level code becomes one chunk."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_fixed(source)

    lines = source.splitlines()
    covered = [False] * (len(lines) + 2)
    out = []

    def span(node):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return start, node.end_lineno

    def emit(symbol, start, end):
        if end < start:
            return
        for i in range(start, end + 1):
            covered[i] = True
        body = "\n".join(lines[start - 1:end])
        for piece in split_long(body):
            if piece.strip():
                out.append({"symbol": symbol, "text": piece})

    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, funcs):
            emit(node.name, *span(node))
        elif isinstance(node, ast.ClassDef):
            c_start, c_end = span(node)
            methods = [n for n in node.body if isinstance(n, funcs)]
            if not methods:
                emit(node.name, c_start, c_end)
                continue
            first = min(span(m)[0] for m in methods)
            emit(node.name, c_start, first - 1)  # class header: docstring + attributes
            for m in methods:
                emit(f"{node.name}.{m.name}", *span(m))

    rest = "\n".join(lines[i - 1] for i in range(1, len(lines) + 1) if not covered[i]).strip()
    for piece in split_long(rest) if rest else []:
        if piece.strip():
            out.append({"symbol": "<module>", "text": piece})
    return out


_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+.])\1{2,}\s*$")


def chunk_docs(path: str, text: str) -> list:
    """Split .rst / .md by headings; the heading becomes the `symbol`."""
    lines = text.splitlines()
    out, title, buf = [], "<intro>", []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for piece in split_long(body):
                out.append({"symbol": title, "text": piece})

    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if path.endswith(".md") and line.startswith("#"):
            flush()
            title, buf = line.lstrip("#").strip(), []
            i += 1
        elif line.strip() and _RST_UNDERLINE.match(nxt) and len(nxt.strip()) >= len(line.strip()):
            flush()
            title, buf = line.strip(), []
            i += 2
        else:
            buf.append(line)
            i += 1
    flush()
    return out
