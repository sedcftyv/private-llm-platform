#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Evaluate FAISS retrieval and BGE reranking against evidence labels."""

import argparse
import json
from pathlib import Path

from private_llm_platform.evaluation.dataset import load_evaluation_dataset
from private_llm_platform.evaluation.retrieval import evaluate_retrieval
from private_llm_platform.knowledge.embedding import (
    SentenceTransformerEmbeddingBackend,
)
from private_llm_platform.knowledge.reranking import TransformersRerankerBackend
from private_llm_platform.knowledge.store import FaissKnowledgeBase


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/knowledge_eval.jsonl"),
    )
    parser.add_argument("--index", type=Path, default=Path("data/knowledge_base"))
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--retrieve-limit", type=int, default=20)
    parser.add_argument("--rerank-limit", type=int, default=20)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--embedding-model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--embedding-model-name", default="bge-small-zh-v1.5")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--reranker-model-name", default="bge-reranker-base")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    output_path = args.output or _default_output_path(args.split)

    samples = load_evaluation_dataset(args.dataset)
    if args.split != "all":
        samples = [sample for sample in samples if sample.split == args.split]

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
    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "embedding_model": embedding_backend.model_name,
        "reranker_model": reranker_backend.model_name,
        **evaluate_retrieval(
            samples,
            knowledge_base,
            reranker_backend,
            retrieve_limit=args.retrieve_limit,
            rerank_limit=args.rerank_limit,
            cutoffs=args.cutoffs,
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        key: report[key]
        for key in (
            "dataset",
            "split",
            "embedding_model",
            "reranker_model",
            "sample_count",
            "evaluated_count",
            "excluded_abstention_count",
            "overall",
        )
    }
    summary["output"] = str(output_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _default_output_path(split: str) -> Path:
    suffix = "" if split == "all" else f"-{split}"
    return Path(f"artifacts/day9/retrieval-evaluation{suffix}.json")


if __name__ == "__main__":
    raise SystemExit(main())
