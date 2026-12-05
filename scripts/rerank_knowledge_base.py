#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Retrieve FAISS candidates and rerank them with a cross-encoder."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from private_llm_platform.knowledge.embedding import (
    SentenceTransformerEmbeddingBackend,
)
from private_llm_platform.knowledge.reranking import (
    TransformersRerankerBackend,
    rerank_search_results,
)
from private_llm_platform.knowledge.store import FaissKnowledgeBase


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--index", type=Path, default=Path("data/knowledge_base"))
    parser.add_argument("--retrieve-limit", type=int, default=20)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--embedding-model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--embedding-model-name", default="bge-small-zh-v1.5")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--reranker-model-name", default="bge-reranker-base")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    embedding_backend = SentenceTransformerEmbeddingBackend(
        args.embedding_model,
        model_name=args.embedding_model_name,
        device=args.device,
    )
    reranker_backend = TransformersRerankerBackend(
        args.reranker_model,
        model_name=args.reranker_model_name,
        device=args.device,
    )
    knowledge_base = FaissKnowledgeBase.load(args.index, embedding_backend)

    retrieval_started = perf_counter()
    candidates = knowledge_base.search(args.query, limit=args.retrieve_limit)
    retrieval_ms = (perf_counter() - retrieval_started) * 1000

    rerank_started = perf_counter()
    results = rerank_search_results(
        args.query,
        candidates,
        reranker_backend,
        limit=args.top_n,
    )
    rerank_ms = (perf_counter() - rerank_started) * 1000

    output = {
        "query": args.query,
        "embedding_model": embedding_backend.model_name,
        "reranker_model": reranker_backend.model_name,
        "candidate_count": len(candidates),
        "result_count": len(results),
        "latency_ms": {
            "retrieval": round(retrieval_ms, 2),
            "rerank": round(rerank_ms, 2),
            "total": round(retrieval_ms + rerank_ms, 2),
        },
        "results": [result.to_dict() for result in results],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
