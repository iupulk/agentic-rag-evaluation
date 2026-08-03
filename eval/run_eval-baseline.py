"""
run_eval.py — score ONE RAG config against the golden set with RAGAS.

This is the ruler. It takes a pipeline + the golden set and emits one row of
numbers, split into two families:

  RETRIEVAL (did the right context come back?)
    - llm_context_precision_with_reference : of the chunks retrieved, how many are
      actually relevant (judged against the reference answer). Low = noisy retrieval.
    - context_recall : did retrieval cover everything the reference answer needs.
      This is the CEILING — if a fact isn't retrieved, no prompt or rerank can save it.

  GENERATION (given the context, was the answer good?)
    - faithfulness : is every claim in the answer grounded in the retrieved context,
      or did the model hallucinate. This is the trust metric.
    - answer_relevancy : does the answer actually address the question asked.

Why the split matters: a wrong final answer has two possible causes that need
OPPOSITE fixes. If context_recall is low, retrieval failed -> fix embeddings/hybrid.
If recall is high but faithfulness is low, the LLM ignored good context -> fix the
prompt/model. A single end-to-end score can't tell you which knob to turn.

API note (RAGAS 0.4.3): we use the classic evaluate() path. It auto-wraps a plain
LangChain chat model and embeddings and injects them into the metrics. The newer
'collections' API only accepts an instructor-wrapped OpenAI-style client, so the
classic path is the clean way to use Claude as judge. It emits deprecation warnings,
which we silence below; migrating to the collections API is a known future task.

Run from the project root:  python eval/run_eval.py
"""
import os
import sys
import json
import types
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

# --- Compatibility shim (MUST run before importing ragas) -------------------
# ragas 0.4.3 hard-imports `langchain_community.chat_models.vertexai.ChatVertexAI`
# at module load. That submodule was REMOVED in langchain-community 0.4.x, so the
# import crashes even though we never touch Vertex AI. 0.4.3 is the newest ragas
# (no patched release to upgrade to), and downgrading langchain-community would
# cascade version conflicts across the langchain/llama-index stack. So we register
# a stub module exposing a dummy ChatVertexAI, which lets ragas's import chain
# complete. Remove once ragas ships a fix (noted as a known follow-up in the README).
_VERTEX_STUB = "langchain_community.chat_models.vertexai"
if _VERTEX_STUB not in sys.modules:
    _m = types.ModuleType(_VERTEX_STUB)
    _m.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules[_VERTEX_STUB] = _m
# ---------------------------------------------------------------------------

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import (
    LLMContextPrecisionWithReference,  # retrieval precision (vs reference answer)
    LLMContextRecall,                  # retrieval recall (the ceiling)
    Faithfulness,                      # generation: grounded, not hallucinated
    ResponseRelevancy,                 # generation: answers the actual question
)
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEmbeddings

warnings.filterwarnings("ignore")  # silence RAGAS classic-path deprecation chatter

# --- make the script runnable from anywhere; resolve the baseline's relative paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)              # so 'sample_docs' / 'chroma_baseline' resolve
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv()                       # ANTHROPIC_API_KEY for both pipeline + judge

# Import AFTER path setup. build_baseline holds the ONE source of truth for the
# baseline config (embed model, chunking, top_k). Future phases swap this import.
import build_baseline as baseline   # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_set.json"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_NAME = "baseline"            # label for this run; change per phase
JUDGE_MODEL = "claude-sonnet-4-6"  # judge != generator (Haiku) on purpose — see chat


def run_pipeline(query_engine, question):
    """Run the RAG pipeline for one question -> (answer_text, [retrieved chunk texts])."""
    resp = query_engine.query(question)
    answer = str(resp)
    contexts = [n.node.get_content() for n in resp.source_nodes]
    return answer, contexts


def main():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    items = golden["items"]
    print(f"Loaded {len(items)} golden questions")

    # 1. Build the pipeline under test (baseline re-indexes 26 chunks; fast).
    print("Building baseline index...")
    index = baseline.build_index()
    query_engine = index.as_query_engine(similarity_top_k=baseline.TOP_K)

    # 2. Run the pipeline on every question -> collect answer + retrieved contexts.
    print("Running pipeline over golden questions...")
    samples = []
    for it in items:
        answer, contexts = run_pipeline(query_engine, it["question"])
        samples.append(SingleTurnSample(
            user_input=it["question"],
            response=answer,
            retrieved_contexts=contexts,
            reference=it["reference_answer"],
        ))
    dataset = EvaluationDataset(samples=samples)

    # 3. The metric split: 2 retrieval, 2 generation.
    metrics = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ]
    metric_cols = [m.name for m in metrics]

    # 4. Judge = Claude Sonnet (stronger than + different from the Haiku generator,
    #    to avoid a model grading its own homework). Embeddings = local MiniLM (free).
    judge = ChatAnthropic(model=JUDGE_MODEL, temperature=0, max_tokens=1024)
    judge_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(f"Scoring with RAGAS (judge = {JUDGE_MODEL}). "
          f"Many LLM calls — give it a few minutes...\n")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        embeddings=judge_embeddings,
    )

    # 5. Per-question table + our metadata so we can slice by category.
    df = result.to_pandas()
    assert len(df) == len(items), "row/item mismatch — ordering assumption broke"
    for col in ("id", "category", "difficulty", "source_doc"):
        df[col] = [it[col] for it in items]

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_q_path = RESULTS_DIR / f"{CONFIG_NAME}_{stamp}_perquestion.csv"
    df.to_csv(per_q_path, index=False)

    # 6. Aggregate: overall, then by category (where the real story lives).
    overall = df[metric_cols].mean()
    print(f"=== OVERALL  (config: {CONFIG_NAME}, n={len(items)}) ===")
    for c in metric_cols:
        print(f"  {c:38} {overall[c]:.3f}")

    print("\n=== BY CATEGORY ===")
    by_cat = df.groupby("category")[metric_cols].mean().round(3)
    print(by_cat.to_string())

    # Append one summary row to the running ablation table — the project's spine.
    summary = {"config": CONFIG_NAME, "timestamp": stamp, "n": len(items)}
    summary.update({c: round(float(overall[c]), 4) for c in metric_cols})
    ablation_path = RESULTS_DIR / "ablation_table.csv"
    row = pd.DataFrame([summary])
    row.to_csv(ablation_path, mode="a", header=not ablation_path.exists(), index=False)

    print(f"\nSaved per-question -> results/{per_q_path.name}")
    print(f"Appended summary  -> results/{ablation_path.name}")


if __name__ == "__main__":
    main()