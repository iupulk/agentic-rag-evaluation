"""
configs.py — the named configurations under test.

Each config differs from a stated comparison point by exactly ONE field. That single
difference is what its row in the ablation table measures.

Phase 3 grid (structure-aware processing throughout), exact_code precision:

                  vector-only          + BM25 hybrid
    MiniLM        0.342 (phase2)       0.583 (phase3c)
    BGE           0.583 (phase3a)      0.861 (phase3b)

    -> the two changes each add ~+0.24 alone and STACK when combined. Testing them
       only in combination would have credited the whole gain to hybrid search.

Run one with:  python eval/run_eval.py phase4b
"""
from pipeline import RagConfig

# --- Phase 0/1: the control. Deliberately naive. ---
BASELINE = RagConfig(
    name="baseline",
    processing="naive",            # docx2txt + fixed-size splitting
)

# --- Control: isolates the chunk-SIZE effect (not an improvement attempt). ---
# Proved small chunks alone do NOT explain Phase 2's gains — naive chunking at this
# size is the worst config tested. Keep this row: a documented negative result.
BASELINE_SMALL = RagConfig(
    name="baseline_small",
    processing="naive",
    chunk_size=128,
)

# --- Phase 2: structure-aware document processing. BEST OVERALL so far. ---
# recall 0.900 -> 0.975 vs baseline. Nothing has beaten it on the overall numbers.
PHASE2 = RagConfig(
    name="phase2_structure",
    processing="structure_aware",  # unstructured partition_docx + chunk_by_title
)

# --- Phase 3a: better embedding model. RESULT: REGRESSION. ---
# Only embed_model changed vs PHASE2. BGE scores higher than MiniLM on public
# benchmarks, but on THIS corpus recall fell 0.975 -> 0.842. Verified the BGE wiring
# is correct, so this is a genuine result, not a bug. Keep the row as evidence.
PHASE3A = RagConfig(
    name="phase3a_bge",
    processing="structure_aware",
    embed_model="BAAI/bge-base-en-v1.5",
)

# --- Phase 3b: hybrid retrieval on top of 3a. Best exact_code score (0.861). ---
PHASE3B = RagConfig(
    name="phase3b_hybrid",
    processing="structure_aware",
    embed_model="BAAI/bge-base-en-v1.5",
    hybrid=True,
)

# --- Phase 3c: hybrid on the MiniLM foundation. Fills the 4th cell of the grid. ---
# Only hybrid changed vs PHASE2. Showed hybrid alone gets exact_code to 0.583, not
# 0.861 — the top score needed BOTH the embedding swap and hybrid together.
PHASE3C = RagConfig(
    name="phase3c_hybrid_minilm",
    processing="structure_aware",
    hybrid=True,
)

# --- Phase 4a: wider net, no reranking. ---
# Only top_k changed vs PHASE2 (5 -> 15). Tests whether simply giving the LLM more
# context helps. Expect recall up (more chances to include the needed fact) and
# precision down (more irrelevant chunks tag along).
PHASE4A = RagConfig(
    name="phase4a_topk15",
    processing="structure_aware",
    top_k=15,
)

# --- Phase 4b: wide net + reranking. The real test. ---
# Fetch 15 with fast search, then a cross-encoder re-scores those 15 against the
# question and keeps the best 5. Compare against PHASE2: both hand the LLM 5 chunks,
# but 4b's 5 are chosen by a far more accurate model from a wider pool.
PHASE4B = RagConfig(
    name="phase4b_rerank",
    processing="structure_aware",
    top_k=5,                                        # what reaches the LLM
    retrieve_k=15,                                  # the wide net
    reranker="cross-encoder/ms-marco-MiniLM-L-6-v2",
)

# CLI alias -> config. config.name is the label used in results/.
REGISTRY = {
    "baseline": BASELINE,
    "baseline_small": BASELINE_SMALL,
    "phase2": PHASE2,
    "phase3a": PHASE3A,
    "phase3b": PHASE3B,
    "phase3c": PHASE3C,
    "phase4a": PHASE4A,
    "phase4b": PHASE4B,
}
