"""
pipeline.py — the ONE configurable RAG pipeline for every phase.

A RagConfig fully describes a run. Each phase changes ONE field, so any movement
in the scores is attributable to that single change.

Processing strategies:
  "naive"           : docx2txt extraction (structure-blind) + fixed-size chunking.
                      Tables flatten, headings detach. The baseline / control.
  "structure_aware" : Unstructured partition_docx (typed elements: Title, Table,
                      NarrativeText...) + chunk_by_title. Tables kept whole as HTML
                      so row/column relationships survive into the search index.

Retrieval strategies:
  hybrid=False : meaning-based (vector) search only. Good at concepts, bad at
                 exact strings like "BR-SUP-004".
  hybrid=True  : vector search FUSED with BM25 keyword search. BM25 ignores meaning
                 and matches literal words, which is what exact codes need.

Reranking:
  retrieve_k : how many chunks the fast search fetches (the "wide net").
  top_k      : how many chunks finally reach the LLM (what RAGAS scores).
  reranker   : if set, a slow-but-accurate model re-scores the retrieve_k chunks
               against the question and keeps only the best top_k.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from llama_index.vector_stores.chroma import ChromaVectorStore

CHROMA_DIR = "chroma_store"       # one store; one collection per config
DOCS_DIR = "sample_docs"


@dataclass
class RagConfig:
    """Everything that defines a single RAG configuration. Each phase changes ONE field."""
    name: str
    processing: str = "naive"                                    # "naive" | "structure_aware"
    chunk_size: int = 512
    chunk_overlap: int = 0
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"  # Phase 3a swapped this
    hybrid: bool = False                                         # Phase 3b/3c turned this on
    top_k: int = 5                            # chunks that reach the LLM (RAGAS scores these)
    retrieve_k: Optional[int] = None          # chunks fetched before reranking; None = top_k
    reranker: Optional[str] = None            # Phase 4b sets this
    llm_model: str = "claude-haiku-4-5-20251001"                 # generator; held constant


def _naive_nodes(docs_dir, cfg):
    """Baseline: whole-document text (structure-blind), split into fixed-size chunks."""
    docs = SimpleDirectoryReader(docs_dir, required_exts=[".docx"]).load_data()
    parser = SentenceSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    return parser.get_nodes_from_documents(docs)


def _structure_aware_nodes(docs_dir, cfg):
    """Structure-aware extraction + chunking via Unstructured.

    Table chunks carry their HTML representation, so "Premium -> retention -> 180 days"
    stays intact instead of collapsing into a bag of words.
    """
    from unstructured.partition.docx import partition_docx
    from unstructured.chunking.title import chunk_by_title

    nodes = []
    for path in sorted(Path(docs_dir).glob("*.docx")):
        elements = partition_docx(filename=str(path))
        chunks = chunk_by_title(
            elements,
            max_characters=cfg.chunk_size,      # keep chunk size comparable to baseline
            combine_text_under_n_chars=150,     # merge tiny fragments (e.g. lone headings)
            skip_table_chunking=True,           # NEVER split a table, even past the cap
        )
        for ch in chunks:
            html = getattr(ch.metadata, "text_as_html", None)
            text = html if html else ch.text
            if text and text.strip():
                nodes.append(TextNode(text=text, metadata={"source": path.name}))
    return nodes


def build_nodes(cfg: RagConfig, docs_dir=DOCS_DIR):
    """Produce the chunks for a config. Shared by BOTH the vector index and BM25."""
    if cfg.processing == "naive":
        return _naive_nodes(docs_dir, cfg)
    if cfg.processing == "structure_aware":
        return _structure_aware_nodes(docs_dir, cfg)
    raise ValueError(f"unknown processing strategy: {cfg.processing!r}")


def build_index(cfg: RagConfig, docs_dir=DOCS_DIR, chroma_dir=CHROMA_DIR):
    """Build (or rebuild) the vector index. Returns (index, nodes) — BM25 needs the nodes."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=cfg.embed_model)
    Settings.llm = Anthropic(model=cfg.llm_model)

    client = chromadb.PersistentClient(path=chroma_dir)
    coll_name = f"blueriver_{cfg.name}"
    try:
        client.delete_collection(coll_name)   # clean rebuild — no stale chunks
    except Exception:
        pass
    collection = client.get_or_create_collection(coll_name)
    storage = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )

    nodes = build_nodes(cfg, docs_dir)
    index = VectorStoreIndex(nodes, storage_context=storage)

    print(f"[{cfg.name}] indexed {collection.count()} chunks "
          f"(processing={cfg.processing}, embed={cfg.embed_model.split('/')[-1]}, "
          f"hybrid={cfg.hybrid}, rerank={'yes' if cfg.reranker else 'no'})")
    return index, nodes


def get_query_engine(cfg: RagConfig, docs_dir=DOCS_DIR, chroma_dir=CHROMA_DIR):
    """Build the index and return the query engine for this config."""
    index, nodes = build_index(cfg, docs_dir, chroma_dir)

    # How many chunks the FAST search fetches. Without a reranker this equals top_k;
    # with one, we cast a wider net and let the reranker cut it back down.
    fetch_k = cfg.retrieve_k or cfg.top_k

    postprocessors = []
    if cfg.reranker:
        from llama_index.core.postprocessor import SentenceTransformerRerank
        # A cross-encoder reads the question and each chunk TOGETHER and scores the
        # real match — far more accurate than vector similarity, but too slow to run
        # over the whole corpus. So it only re-scores the fetch_k shortlist.
        postprocessors.append(
            SentenceTransformerRerank(model=cfg.reranker, top_n=cfg.top_k)
        )

    if not cfg.hybrid:
        return index.as_query_engine(
            similarity_top_k=fetch_k,
            node_postprocessors=postprocessors,
        )

    # --- Hybrid: fuse meaning-based (vector) search with BM25 keyword search ---
    from llama_index.core.retrievers import QueryFusionRetriever
    from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.retrievers.bm25 import BM25Retriever

    vector_retriever = index.as_retriever(similarity_top_k=fetch_k)
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=fetch_k)

    fusion = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=fetch_k,
        # num_queries=1 DISABLES LlamaIndex's default LLM query rewriting (default 4).
        # Leaving it on would change TWO things at once and make the row unattributable.
        num_queries=1,
        # BM25 and vector scores use different scales, so we merge by POSITION in each
        # list (reciprocal rank fusion) rather than by raw score.
        mode=FUSION_MODES.RECIPROCAL_RANK,
        use_async=False,   # simpler + avoids event-loop issues on Windows
        verbose=False,
    )
    return RetrieverQueryEngine.from_args(
        fusion, node_postprocessors=postprocessors
    )
