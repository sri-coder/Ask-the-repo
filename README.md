# Ask the Repo

A search tool for the scikit-learn codebase. You paste in a bug report or a question, like *"Where is the validation of sample_weight implemented?"*, and it points you to the files most likely to matter, plus related past issues and pull requests.

![demo](docs/demo.png)

I built this to learn how to tell whether a search system is actually getting better, not just how to build one. So most of the project is the testing: 731 real questions with known answers, and a set of experiments to see what helps and what doesn't. Everything runs on a laptop CPU with free tools.

## The short version

- I built the test set automatically from scikit-learn's own history. When a GitHub issue was fixed by a pull request, the files that PR changed are the "right answer" for that issue.
- The best setup splits code at function/class boundaries and combines keyword search with embedding search. It beat my plain baseline, but only modestly.
- A reranking model I expected to help made things worse.
- About 16% of the time, the right file doesn't make the top 5. Roughly half of those are fixes in shared helper code that the issue never mentions.

## How I tested it

**The questions.** Each question is a real GitHub issue (title and text). The correct answer is the set of source files changed by the pull request that fixed it.

I started with 6,000 merged PRs. 1,112 of them close at least one issue, which gave 1,163 unique issues. Then I filtered:

| Removed | Count |
|---|---|
| Bot-generated "CI failed" issues (not real questions) | 125 |
| Fix didn't touch source code (docs, tests or CI only) | 253 |
| Fix touched too many files to be a clean label | 53 |
| Issue text too short | 1 |

That left **731 questions**. I split them by date: the older 511 are the *dev* set (used to make design choices), and the newest 220 are the *test* set, which I ran once at the end.

**No peeking.** When the system answers a question, it can't see that issue, the PR that fixed it, or anything posted after the question was asked. I also left out the changelog, since it describes the fixes in plain words.

**Checking the labels.** Automatic labels can be wrong, so I checked 50 random questions by hand, comparing each issue with the files its fix changed. 45 matched clearly, 3 partly, none were wrong, and 2 I couldn't tell. That's 45 of 48 (94%, with a 95% range of 83-98%). I judged this by matching the component the issue talks about to the changed files, so it shows the labels are plausible, not that each one is exactly where the bug lives. This audit also caught the bot-generated issues, which is why that filter exists.

## Results

Two measures: **hit@5** is the share of questions where at least one correct file is in the top 5. **MRR** is the average of 1/rank of the first correct file, so higher is better and 1.0 would mean the right file is always first.

**Dev set (511 questions)**

| Setup | MRR | Recall@1 | Recall@5 | Recall@10 | hit@5 |
|---|---|---|---|---|---|
| Baseline: fixed-size chunks + embeddings | 0.681 | 0.493 | 0.744 | 0.810 | 0.814 |
| Smarter chunks + keyword search (BM25) | 0.685 | 0.522 | 0.721 | 0.784 | 0.793 |
| Smarter chunks + embeddings | 0.715 | 0.537 | 0.757 | 0.828 | 0.824 |
| Smarter chunks + hybrid + reranker | 0.693 | 0.498 | 0.759 | 0.827 | 0.830 |
| **Smarter chunks + hybrid (embeddings + BM25)** | **0.745** | **0.568** | **0.770** | 0.827 | **0.841** |

**Test set (220 questions, run once)**

| Setup | MRR | Recall@1 | Recall@5 | Recall@10 | hit@5 |
|---|---|---|---|---|---|
| Baseline | 0.627 | 0.474 | 0.680 | 0.761 | 0.741 |
| Smarter chunks + embeddings | 0.651 | 0.499 | 0.702 | 0.761 | 0.759 |
| **Smarter chunks + hybrid (final)** | **0.665** | **0.505** | **0.727** | **0.797** | **0.791** |

"Smarter chunks" means code is split at function, method and class boundaries and docs at headings, instead of into fixed-size pieces.

**Is the difference real, or luck?** I resampled the questions 10,000 times (a bootstrap) to get a 95% range for each gain. If the range includes zero, I can't rule out luck.

- Smarter chunking: MRR +0.035 on dev (range +0.013 to +0.056). Clearly real, but small.
- Adding keyword search to embeddings: +0.030 (range +0.004 to +0.054). Borderline.
- Both together: MRR 0.681 to 0.745 on dev, a gain of +0.064 (range +0.035 to +0.092).
- On the held-out test set, the gains point the same way but are smaller. MRR rose 0.627 to 0.665 (+0.037, range -0.002 to +0.078), which I can't confidently call more than luck with only 220 questions. hit@5 rose from 74% to 79% (+5 points, range about +1 to +9).
- The reranker (a general-purpose model trained on web search) made MRR *worse* by 0.052 (range -0.082 to -0.022) and was about 3x slower. I didn't dig into why. My guess is that it isn't suited to long GitHub issues and code.
- In the top 10, every setup finds a correct file for roughly 86-89% of questions. The differences are mostly in how often it's ranked first.

## Where it fails

On the dev set, 81 of 511 questions (16%) have no correct file in the top 5. For about 23 of them it's at rank 6-10, and for about 58 it isn't in the top 10 at all. I read through a random 20 of the failures and sorted them by hand:

| Why it failed | Count | Share (n=20, so rough) |
|---|---|---|
| The fix was in shared helper code the issue never names (Cython kernels, parameter validation, base classes) | 10 | about 50% |
| The issue names the right class or function, but other files ranked higher | 8 | about 40% |
| Vague issue | 1 | 5% |
| The label looks wrong | 1 | 5% |

These categories are my own judgment calls, and with only 20 cases the shares are rough.

## Things to keep in mind

- **The code is a current snapshot.** I indexed the current scikit-learn code, which already includes fixes for old issues, so my scores are probably a bit optimistic. The proper check is to index code from before each period. I haven't done it.
- **"Solved" means finding a file the fix changed.** Fixes that touch several places, or only docstrings, make that label noisy.
- **Only issues with a linked fix are indexed**, so "has this been reported before?" works better here than it would on a real tracker.
- **The test set is small** (220), so its ranges are wide. The audit (50) and failure review (20) are small and were done by one person.
- **I only ran one embedding model.** Configs for two more exist, but I didn't run them.
- **I didn't evaluate generated answers.** There's an optional answer-writing feature (using a local Ollama model or a free Gemini key), but I only measured the search part.
- **Timings are rough** and depend on how busy my laptop was: about 0.1 s per search for embeddings alone, 1-3 s for hybrid. Hybrid is mostly slow because the BM25 library I used is plain Python.

## What I'd try next

- Look up class and function names mentioned in the issue directly (for example `SelectKBest` straight to its file).
- Add the files imported by the top results, to catch the "shared helper" failures.
- Try an embedding model made for code.
- Speed up the BM25 part.
- Evaluate the quality of the generated answers.

I haven't tried these. I didn't tune further after seeing the test results.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # add a free, read-only GitHub token as GITHUB_TOKEN
python -m tests.smoke_test         # quick check that everything is wired up (no downloads)

python -m ingest.fetch_github --max-prs 6000
python -m eval.build_eval_set
git clone https://github.com/scikit-learn/scikit-learn ../scikit-learn
python -m ingest.build_corpus --repo-dir ../scikit-learn --chunking fixed
python -m ingest.build_corpus --repo-dir ../scikit-learn --chunking ast
python -m index.build_index --config configs/baseline.yaml
python -m index.build_index --config configs/ast_vector.yaml

python -m eval.run_retrieval_eval --config configs/ast_hybrid.yaml --split dev
python -m eval.compare_runs
python -m eval.significance runs/baseline_fixed_minilm_vector.json runs/ast_minilm_hybrid.json
```

The downloaded data isn't in this repo (it comes from public GitHub issues), so run the steps above to recreate it. `results/` has my filter report, the label audit, and the raw results of my runs.

To try the search app:

```bash
ATR_CONFIG=configs/ast_hybrid.yaml python app.py                  # macOS / Linux
$env:ATR_CONFIG="configs/ast_hybrid.yaml"; python app.py          # Windows PowerShell
```

## How I built this

I built this with an AI coding assistant (Claude), which wrote most of the code while I directed the project. I ran every experiment on my own machine, did the manual label check and the failure review, and all numbers above come from my runs.

## What's where

```
ingest/      download GitHub data, split code and docs into chunks
index/       turn chunks into embeddings and store them
retrieval/   search (embeddings, BM25, hybrid), reranker, the "no peeking" filter
eval/        build the test set, score the searches, significance tests, audit tools
llm/, rag/   optional answer generation
api/, app.py the web API and the search page
configs/     one small file per experiment
tests/       a quick offline check
```