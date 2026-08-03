# Evaluation-Driven RAG: What Actually Improves Retrieval-Augmented Generation?

A measurement-driven study of a RAG (Retrieval-Augmented Generation) question-answering
system. Instead of *assuming* which design choices improve answer quality, this project
**measures** them — one change at a time, against a fixed test set — and shows which
factors matter, which don't, and which popular "upgrades" actually make things worse.

The document collection is a **synthetic** set of support documents for a fictional
company ("BlueRiver Legal Platforms").

![What each change contributed to retrieval quality](results/baseline_vs_best.png)

---

## The question this answers

A RAG system answers a question in two steps: it **searches** a collection of documents
for relevant passages, then **writes** an answer from them. There are dozens of knobs you
can turn — how you read the documents, how you split them into pieces, which search method
you use, whether you re-rank the results before answering. Most guides say these things
"help." This project asks the question: *by how much, on this data, and proven how?*

## How the measurement works

Every configuration is scored the exact same way, so comparisons are fair:

- A **fixed set of 20 test questions**, each with a known-correct reference answer.
- Questions are grouped by *what makes them hard* — exact figures, document codes, table
  lookups, multi-fact questions, reworded questions, hidden "you can't do that" rules(type constraint in the rule list), and
  step-by-step procedures — so we can see *where* each change helps or hurts.
- Four automatic scores (via the [RAGAS](https://github.com/explodinggradients/ragas)
  evaluation library), split into two groups:

| Score | In plain terms |
|---|---|
| **Context precision** | Of the passages it pulled, how many were actually useful? (less junk) |
| **Context recall** | Did it pull *everything* needed to answer? |
| **Faithfulness** | Did the answer stick to the documents, instead of making things up? |
| **Answer relevancy** | Did it answer the question that was actually asked? |

The split matters: a wrong answer is either a **search** failure or a **writing** failure,
and those need opposite fixes. Scoring them separately tells you which one to work on.

The single most important rule of the project: **the test set and the scoring never
change between experiments.** Change the ruler and every past measurement becomes
meaningless. Each experiment changes exactly **one** part of the system, so any movement
in the scores can be traced to that one cause.
---
Reranking (Phase 4b)

SentenceTransformerRerank — a LlamaIndex component that runs a cross-encoder reranker as a post-processing step on retrieved results. It's the wrapper/machinery; it doesn't score anything itself — it runs whatever reranker model you give it.

cross-encoder/ms-marco-MiniLM-L-6-v2 — the specific reranker model plugged into that wrapper. Unlike embedding search (which encodes the question and each chunk into vectors separately and compares by distance), a cross-encoder reads the question and a chunk together as one input and outputs a single relevance score for that pair. This is more accurate because it can weigh how the question's words relate to the chunk's words directly — but too slow to run over the whole corpus, so it's used only to re-score a shortlist. (Note: this MiniLM is a reranker model, unrelated to the MiniLM used for embeddings despite the shared name.)

How reranking is controlled — two settings:

retrieve_k = 15 — the fast search fetches a wide net of 15 candidate chunks.
top_k = 5 — the cross-encoder re-scores all 15 and only the best 5 survive to the language model.

Because the final 5 are chosen by a far more accurate model than the initial search, fewer irrelevant chunks reach the LLM — which is what lifts precision (0.71 → 0.85). 
The reranker runs live during retrieval and never sees the reference answers which are in rules(golden_set.json); those are used only afterward, by the evaluation judge(the LLM RAGAS uses to score), 
to score the result.
---

## Key findings

**1. Reading documents properly was the biggest reliable win.**
Replacing naive text extraction (which flattens tables into a jumble and cuts headings off
from their content) with *structure-aware* parsing lifted recall from **0.90 to 0.975**. A
separate control experiment confirmed this came from respecting document **structure** —
not merely from producing smaller chunks.

**2. Reranking gave the biggest precision win.**
Fetching 15 candidate passages and letting a second, smarter model re-read them and keep
the best 5 lifted precision from **0.71 to 0.85**. It was also the most effective fix for
exact-code lookups (finding document "BR-SUP-004"): structure-aware processing had actually
*dropped* those to 0.34, and reranking recovered them to **0.81** — went passing the 0.61 baseline score.

**3. A "better" embedding model made things worse.**
Swapping the small searcrete rh model for one with higher public benchmark scores (BGE) actually
**regressed** on this data (recall 0.975 → 0.84). Higher leaderboard numbers didn't
transfer to this corpus — a conceminder to test on *your* data rather than trust
rankings.

**4. Some improvements only work in combination.**
Keyword search and the embedding swap each fixed exact-code lookups *halfway*; only
together did they reach the top score. Had they only ever been tested together, we would
have wrongly credited the whole gain to one of them.

---

## Full results (ablation table)

Higher is better for every score. Bold marks the best result in each column.

| Config | What changed | Precision | Recall | Faithful. | Ans. Rel. | Judge |
|---|---|:---:|:---:|:---:|:---:|:---:|
| `baseline` | naive extraction + fixed chunks + meaning search | 0.702 | 0.900 | **0.962** | 0.911 | Sonnet |
| `baseline_small` | control: baseline with smaller chunks | 0.625 | 0.725 | 0.895 | 0.865 | Sonnet |
| `phase2` | structure-aware document processing | 0.721 | **0.975** | 0.938 | 0.922 | Sonnet |
| `phase3a` | + higher-rated embedding model (BGE) | 0.664 | 0.842 | 0.927 | 0.793 | Sonnet |
| `phase3b` | BGE + keyword (hybrid) search | 0.670 | 0.833 | 0.924 | 0.820 | Sonnet |
| `phase3c` | keyword search on original embeddings | 0.655 | 0.917 | 0.933 | 0.870 | Sonnet |
| `phase2` (re-scored) | structure-aware processing | 0.709 | **0.975** | 0.891 | 0.923 | Haiku |
| **`phase4b`** | **structure-aware + reranking (winner)** | **0.854** | 0.917 | 0.921 | 0.862 | Haiku |

**Reading notes :**
- Rows 1–6 were scored by one judge model (Claude Sonnet); the final two use a cheaper
  judge (Claude Haiku) to cut cost. Phase 2 was re-scored under **both** judges and the
  numbers came out nearly identical — confirming the judge switch didn't distort the final
  comparison.
- The two rows to compare for the reranking decision are the last two (`phase2` vs
  `phase4b`), because they share the same judge and the same 20 questions.


---

## The headline: naive baseline vs. best setup

| | Naive baseline | Best setup (structure-aware + reranking) |
|---|:---:|:---:|
| Useful passages retrieved (precision) | 0.70 | **0.85** |
| Exact-code lookups | 0.61 | **0.81** |
| Everything needed retrieved (recall) | 0.90 | **0.92** |



---

## What each step changed (one variable at a time)

- **`baseline`** — naive: plain-text extraction, fixed-size chunks, meaning-based search only.
- **`baseline_small`** — a *control*: baseline with smaller chunks, to isolate the effect of chunk size by itself.
- **`phase2`** — structure-aware document processing (tables kept whole, headings kept with their content).
- **`phase3a`** — swapped the embedding (search) model for a higher-rated one.
- **`phase3b`** — added keyword search alongside meaning-based search.
- **`phase3c`** — keyword search on the *original* embedding model, to complete the comparison and see which change caused what.
- **`phase4b`** — the winner: structure-aware processing **+** reranking.

---

## Run it yourself

**Requirements:** Python 3.11+ (developed on 3.13) and an
[Anthropic API key](https://console.anthropic.com).

```bash
# 1. Set up the environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

# 2. Add your API key
copy .env.example .env            # Windows  (cp on macOS/Linux)
# then open .env and paste your key

# 3. Run any configuration
python eval/run_eval.py baseline
python eval/run_eval.py phase2
python eval/run_eval.py phase4b
```

Each run rebuilds the search index, answers all 20 questions, scores them, prints an
overall + per-category breakdown, and appends a row to `results/ablation_table.csv`.


---

## Project structure

```
agentic-rag-evaluation/
├── pipeline.py            # the configurable RAG pipeline (all strategies live here)
├── configs.py             # the named configurations under test (baseline … phase4b)
├── eval/
│   ├── run_eval.py        # the evaluation harness (runs a config, scores it with RAGAS)
│   ├── golden_set.json    # the 20 fixed test questions + reference answers
│   └── inspect_golden.py  # sanity-checks the test set
├── sample_docs/           # the synthetic BlueRiver documents
├── results/               # ablation_table.csv + per-run score files
├── requirements.txt
├── .env.example           # API-key template (copy to .env)
└── README.md
```


---

## Tech stack

- **[LlamaIndex](https://www.llamaindex.ai/)** — RAG pipeline framework
- **[Unstructured](https://unstructured.io/)** — structure-aware document parsing
- **[ChromaDB](https://www.trychroma.com/)** — vector (meaning-based) search
- **BM25** — keyword search
- **Cross-encoder reranker** (sentence-transformers) — result re-ranking
- **[RAGAS](https://github.com/explodinggradients/ragas)** — automatic evaluation
- **[Claude](https://www.anthropic.com/)** (Anthropic) — answer generation + evaluation judge

---

## Honest limitations

- **Small test set.** 20 questions is enough to trust the large gaps, not the small ones.
  The natural next step to harden the conclusions is expanding to 50+ questions and
  re-running the finalists.

