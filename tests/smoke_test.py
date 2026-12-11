"""End-to-end smoke test on a synthetic mini-repo. No downloads, no GPU, no keys:
it uses the offline `debug:hash` embedder and the `debug` LLM, so it checks that
the WIRING works. It says nothing about real-world retrieval quality.

    python -m tests.smoke_test
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (source file, class, concepts that appear in its code, three distinct bug reports)
MODULES = [
    ("sklearn/preprocessing/_data.py", "StandardScaler", "variance mean sparse partial_fit scaling",
     ["computes wrong variance for constant features", "with_mean fails on sparse matrices",
      "partial_fit drifts the running mean"]),
    ("sklearn/linear_model/_logistic.py", "LogisticRegression", "lbfgs solver regularization multinomial class_weight",
     ["lbfgs solver does not converge with strong regularization",
      "multinomial loss differs from the documentation", "class_weight balanced is ignored by liblinear"]),
    ("sklearn/cluster/_kmeans.py", "KMeans", "centroids init n_init inertia cluster sample_weight",
     ["init centroids ignored when n_init is auto", "empty cluster handling produces duplicate centroids",
      "inertia is wrong with sample_weight"]),
    ("sklearn/tree/_classes.py", "DecisionTreeClassifier", "split criterion entropy max_depth importances",
     ["split criterion entropy gives a different tree", "max_depth is not respected with monotonic constraints",
      "feature importances sum to zero for stumps"]),
    ("sklearn/decomposition/_pca.py", "PCA", "explained variance randomized svd n_components inverse_transform",
     ["explained variance ratio is wrong for randomized svd", "n_components mle fails with few samples",
      "inverse_transform loses the mean"]),
    ("sklearn/neighbors/_classification.py", "KNeighborsClassifier", "neighbors metric precomputed distance kd_tree brute",
     ["neighbors with a precomputed distance metric crash", "weights distance returns nan for duplicate points",
      "kd_tree and brute disagree on ties"]),
]


def iso(d: datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def make_source(cls: str, concepts: str) -> str:
    snake = "".join("_" + c.lower() if c.isupper() else c for c in cls).lstrip("_")
    return textwrap.dedent(f'''\
        """Implementation of {cls}: {concepts}."""
        import numpy as np

        def _check_{snake}_input(X):
            """Validate the input array for {cls}."""
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError("Expected 2D array for {cls}")
            return X

        class {cls}:
            """{cls} estimator. Handles {concepts}."""

            def __init__(self, copy=True):
                self.copy = copy

            def fit(self, X, y=None):
                """Fit {cls} to the training data."""
                X = _check_{snake}_input(X)
                self.n_features_in_ = X.shape[1]
                return self

            def predict(self, X):
                """Predict with the fitted {cls}."""
                return _check_{snake}_input(X).sum(axis=1)
        ''')


def build_fixture(tmp: Path):
    repo = tmp / "repo"
    for path, cls, concepts, _ in MODULES:
        p = repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(make_source(cls, concepts))
    (repo / "sklearn/utils").mkdir(parents=True, exist_ok=True)
    (repo / "sklearn/utils/validation.py").write_text(
        'def check_array(X):\n    """Generic input validation helper."""\n    return X\n')
    (repo / "sklearn/preprocessing/tests").mkdir(parents=True, exist_ok=True)
    (repo / "sklearn/preprocessing/tests/test_data.py").write_text("def test_scaler():\n    assert True\n")
    (repo / "doc/modules").mkdir(parents=True, exist_ok=True)
    (repo / "doc/modules/preprocessing.rst").write_text(
        "Preprocessing\n=============\n\nScaling\n-------\n\nStandardScaler removes the mean.\n")
    (repo / "doc/whats_new").mkdir(parents=True, exist_ok=True)
    (repo / "doc/whats_new/v1.5.rst").write_text(
        "Version 1.5\n===========\n\nFixed StandardScaler NaN bug LEAKYCHANGELOG.\n")

    start, recs = datetime(2024, 1, 1), []

    def rec(pr_n, iss_n, files, changed, title, body, created):
        closed = created + timedelta(days=5)
        return {"pr": {"number": pr_n, "title": f"Fix #{iss_n}", "body": f"Fixes #{iss_n}",
                       "url": f"https://example.com/pull/{pr_n}", "created_at": iso(created),
                       "merged_at": iso(closed), "changed_files_count": changed,
                       "files": [{"path": f, "additions": 3, "deletions": 1, "change_type": "MODIFIED"}
                                 for f in files]},
                "issues": [{"number": iss_n, "title": title, "body": body,
                            "url": f"https://example.com/issues/{iss_n}", "created_at": iso(created),
                            "closed_at": iso(closed), "labels": ["Bug"],
                            "comments": [{"author": "maintainer", "is_bot": False, "created_at": iso(created),
                                          "body": "Thanks for the report, I can reproduce this on main."}]}]}

    n = 100
    for j in range(3):                               # each module reports 3 bugs over time
        for m, (path, cls, _, problems) in enumerate(MODULES):
            problem = problems[j]
            created = start + timedelta(days=(j * len(MODULES) + m) * 10)
            body = (f"I am using {cls} from {path.replace('/', '.')[:-3]}. When I call {cls}().fit(X) "
                    f"with my data, it {problem}. This used to work in the previous release.")
            recs.append(rec(1000 + n, n, [path, path.rsplit("/", 1)[0] + "/tests/test_x.py"], 2,
                            f"{cls} {problem}", body, created))
            n += 1
    long_body = "A long description of a problem that touches very many files in the project. " * 3
    recs.append(rec(2000, 900, [f"sklearn/m{i}.py" for i in range(4)], 45, "Huge refactor", long_body, start))
    recs.append(rec(2001, 901, ["doc/modules/preprocessing.rst"], 1, "Docs typo", long_body, start))

    raw = tmp / "raw" / "prs.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return repo, raw


def write_configs(tmp: Path) -> Path:
    cdir = tmp / "configs"
    cdir.mkdir()
    base = ("name: smoke_ast_vector\nchunking: ast\nembedding_model: debug:hash\nretrieval: vector\n"
            "reranker: null\nllm: {provider: debug, model: stub}\n")
    (cdir / "base.yaml").write_text(base)
    variants = {
        "fixed_vector": "chunking: fixed",
        "ast_bm25": "retrieval: bm25",
        "ast_hybrid": "retrieval: hybrid",
        "ast_rerank": "retrieval: hybrid\nreranker: debug:overlap",
        "ast_qdrant": "retrieval: vector\nvector_store: qdrant",
    }
    for name, body in variants.items():
        (cdir / f"{name}.yaml").write_text(f"base: base.yaml\nname: smoke_{name}\n{body}\n")
    return cdir


def run(args, env):
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED: python -m {' '.join(args)}\n--- stdout\n{r.stdout[-1500:]}\n--- stderr\n{r.stderr[-2500:]}")
        sys.exit(1)
    return r.stdout


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        sys.exit(1)


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        data, runs = tmp / "data", tmp / "runs"
        env = {**os.environ, "ATR_DATA_DIR": str(data), "ATR_RUNS_DIR": str(runs)}
        os.environ.update(ATR_DATA_DIR=str(data), ATR_RUNS_DIR=str(runs))
        repo, raw = build_fixture(tmp)
        cdir = write_configs(tmp)

        print("1. eval set")
        run(["eval.build_eval_set", "--raw", str(raw), "--out-dir", str(data / "eval")], env)
        report = json.loads((data / "eval" / "filter_report.json").read_text())
        check(report["kept"] == 18, f"kept 18 questions (got {report['kept']})")
        check(report["dropped"].get("pr_touches_over_30_files") == 1, "huge-PR example filtered")
        check(report["dropped"].get("no_source_files_changed") == 1, "docs-only example filtered")
        eval_rows = [json.loads(l) for l in (data / "eval" / "eval_set.jsonl").read_text().splitlines()]
        check(all(not g.endswith("test_x.py") for r in eval_rows for g in r["gold_files"]), "test files never gold")

        print("2. corpus")
        for chunking in ("ast", "fixed"):
            run(["ingest.build_corpus", "--repo-dir", str(repo), "--raw", str(raw), "--chunking", chunking], env)
        chunks = [json.loads(l) for l in (data / "corpus/ast/chunks.jsonl").read_text().splitlines()]
        kinds = {c["kind"] for c in chunks}
        check({"code", "doc", "issue", "issue_comment", "pr"} <= kinds, f"all chunk kinds present {sorted(kinds)}")
        check(not any("LEAKYCHANGELOG" in c["text"] for c in chunks), "whats_new changelog excluded")
        check(any(c["symbol"] == "StandardScaler.fit" for c in chunks), "AST chunk per method (StandardScaler.fit)")
        check(not any((c["path"] or "").endswith("test_data.py") for c in chunks), "test files not indexed")

        print("3. indexes")
        for cfg in ("ast_bm25", "fixed_vector", "ast_hybrid", "ast_qdrant"):
            run(["index.build_index", "--config", str(cdir / f"{cfg}.yaml")], env)
        check((data / "index" / "ast__debug-hash" / "qdrant").exists(), "qdrant local index built")

        print("4. retrieval eval (all configs)")
        results = {}
        for cfg in ("fixed_vector", "ast_bm25", "ast_hybrid", "ast_rerank", "ast_qdrant"):
            run(["eval.run_retrieval_eval", "--config", str(cdir / f"{cfg}.yaml"), "--split", "all"], env)
            results[cfg] = json.loads((runs / f"smoke_{cfg}.json").read_text())["metrics"]
            print(f"       {cfg:14s} R@5={results[cfg]['recall@5']:.2f} MRR={results[cfg]['mrr']:.2f}")
        for cfg in ("ast_bm25", "ast_hybrid", "ast_rerank"):
            check(results[cfg]["mrr"] > 0.6, f"{cfg} MRR > 0.6 on synthetic data ({results[cfg]['mrr']:.2f})")
        check(results["ast_qdrant"]["mrr"] > 0.6, "qdrant-backed vector search works")

        print("5. leakage guard")
        from rag.common import exclude_for, load_config
        from retrieval.search import Retriever
        retr = Retriever(load_config(cdir / "ast_hybrid.yaml"))
        leaks = 0
        for q in eval_rows:
            ex = exclude_for(q)
            for h in retr.search(q["question"], exclude=ex):
                bad = (h.get("issue_number") == q["issue_number"] or h.get("pr_number") == q["pr_number"]
                       or (h["visible_from"] and h["visible_from"] >= q["issue_created_at"]))
                leaks += bool(bad)
        check(leaks == 0, "no own-issue / own-PR / future chunk ever retrieved")
        check(any(h["kind"] in ("issue", "pr") for h in retr.search(eval_rows[-1]["question"], exclude=exclude_for(eval_rows[-1]))),
              "past issues/PRs still retrievable for the newest question")

        print("6. generation eval + tools")
        run(["eval.run_generation_eval", "--config", str(cdir / "ast_hybrid.yaml"), "--n", "5", "--split", "all"], env)
        gen = json.loads((runs / "smoke_ast_hybrid__gen.json").read_text())["summary"]
        check(gen["n_judged"] == 5, f"5 answers judged ({gen['n_judged']})")
        table = run(["eval.compare_runs"], env)
        check("smoke_ast_hybrid" in table, "comparison table lists runs")
        run(["eval.failure_analysis", "--run", str(runs / "smoke_ast_bm25.json"), "--n", "5"], env)
        check((runs / "smoke_ast_bm25.failures.csv").exists(), "failure-analysis CSV written")

        print("7. API")
        from fastapi.testclient import TestClient
        from api.main import create_app
        from llm.factory import get_provider
        from rag.pipeline import RAGPipeline
        cfg = load_config(cdir / "ast_hybrid.yaml")
        app = create_app(RAGPipeline(Retriever(cfg), get_provider(cfg["llm"])), db_path=tmp / "log.sqlite")
        c = TestClient(app)
        check(c.get("/health").json()["status"] == "ok", "/health")
        body = {"query": "StandardScaler raises ValueError with NaN values", "top_k": 5}
        r1, r2 = c.post("/search", json=body).json(), c.post("/search", json=body).json()
        check(r1["cache_hit"] is False and r2["cache_hit"] is True, "second identical /search is a cache hit")
        check("sklearn/preprocessing/_data.py" in r1["likely_files"], "/search finds the right file")
        a = c.post("/ask", json=body).json()
        check(a["answer"] and a["sources"], "/ask returns answer + sources")
        s = c.get("/stats").json()
        check(s["total_requests"] == 3 and "search" in s["endpoints"], "/stats aggregates the request log")
        check(c.post("/search", json={"query": "x"}).status_code == 422, "input validation rejects short queries")

        print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
