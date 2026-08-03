"""
run_eval.py — score ONE named RAG config against the golden set with RAGAS.

Usage (from project root):
    python eval/run_eval.py baseline
    python eval/run_eval.py phase2

Metric split (see the golden-set design notes for the full rationale):
  RETRIEVAL : llm_context_precision_with_reference, context_recall
  GENERATION: faithfulness, answer_relevancy
A wrong answer is either a retrieval failure (fix embeddings/parsing/hybrid) or a
generation failure (fix prompt/model). The split tells you which. Faithfulness is
already saturated at baseline, so watch precision / recall / answer_relevancy.
"""
import os
import sys
import json
import types
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

# --- Compatibility shim (MUST run before importing ragas) -------------------
# ragas 0.4.3 hard-imports langchain_community.chat_models.vertexai.ChatVertexAI,
# which langchain-community 0.4.x removed. We never use Vertex AI; register a stub
# so ragas's import chain completes. Remove once ragas ships a fix (README follow-up).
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

warnings.filterwarnings("ignore")  # silence classic-path deprecation chatter

# --- run from anywhere; resolve the pipeline's relative paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)                 # so 'sample_docs' / 'chroma_store' resolve
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv()                          # ANTHROPIC_API_KEY for pipeline + judge

import pipeline                        # noqa: E402  (import after path setup)
from configs import REGISTRY           # noqa: E402

GOLDEN_PATH = PROJECT_ROOT / "eval" / "golden_set.json"
RESULTS_DIR = PROJECT_ROOT / "results"
#JUDGE_MODEL = "claude-sonnet-4-6"      # judge != generator (Haiku), to avoid self-grading
JUDGE_MODEL = "claude-haiku-4-5-20251001" 

def run_pipeline(query_engine, question):
    """Run the RAG pipeline for one question -> (answer_text, [retrieved chunk texts])."""
    resp = query_engine.query(question)
    return str(resp), [n.node.get_content() for n in resp.source_nodes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="baseline",
                    choices=list(REGISTRY.keys()),
                    help="which config to evaluate (default: baseline)")
    args = ap.parse_args()
    cfg = REGISTRY[args.config]

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    items = golden["items"]
    print(f"Config '{cfg.name}' | {len(items)} golden questions\n")

    # 1. Build the pipeline under test.
    query_engine = pipeline.get_query_engine(cfg)

    # 2. Run it on every question -> answer + retrieved contexts.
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

    # 3. Metric split: 2 retrieval, 2 generation.
    metrics = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ]
    metric_cols = [m.name for m in metrics]

    # 4. Judge = Sonnet (stronger than + different from the Haiku generator).
    #    max_tokens=4096 so the judge never truncates mid-evaluation (the earlier
    #    LLMDidNotFinishException). Embeddings = local MiniLM (free).
    judge = ChatAnthropic(model=JUDGE_MODEL, temperature=0, max_tokens=4096)
    judge_embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(f"Scoring with RAGAS (judge = {JUDGE_MODEL}). A few minutes...\n")
    result = evaluate(dataset=dataset, metrics=metrics,
                      llm=judge, embeddings=judge_embeddings)

    # 5. Per-question table + our metadata for slicing.
    df = result.to_pandas()
    assert len(df) == len(items), "row/item mismatch — ordering assumption broke"
    for col in ("id", "category", "difficulty", "source_doc"):
        df[col] = [it[col] for it in items]

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_q_path = RESULTS_DIR / f"{cfg.name}_{stamp}_perquestion.csv"
    df.to_csv(per_q_path, index=False)

    # 6. Aggregate: overall + by category.
    overall = df[metric_cols].mean()
    print(f"=== OVERALL  (config: {cfg.name}, n={len(items)}) ===")
    for c in metric_cols:
        print(f"  {c:38} {overall[c]:.3f}")
    print("\n=== BY CATEGORY ===")
    print(df.groupby("category")[metric_cols].mean().round(3).to_string())

    # 7. Upsert one summary row into the ablation table (one row per config).
    summary = {"config": cfg.name, "timestamp": stamp, "n": len(items)}
    summary.update({c: round(float(overall[c]), 4) for c in metric_cols})
    ablation_path = RESULTS_DIR / "ablation_table.csv"
    new_row = pd.DataFrame([summary])
    if ablation_path.exists():
        existing = pd.read_csv(ablation_path)
        existing = existing[existing["config"] != cfg.name]   # replace old row
        out = pd.concat([existing, new_row], ignore_index=True)
    else:
        out = new_row
    out.to_csv(ablation_path, index=False)

    print(f"\nSaved per-question -> results/{per_q_path.name}")
    print(f"Updated ablation   -> results/{ablation_path.name}")


if __name__ == "__main__":
    main()
