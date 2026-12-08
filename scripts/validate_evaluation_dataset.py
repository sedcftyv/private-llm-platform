#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Validate evaluation JSONL labels against deterministic document chunks."""

import argparse
import json
from pathlib import Path

from private_llm_platform.evaluation.dataset import (
    dataset_summary,
    load_evaluation_dataset,
    validate_dataset_evidence,
)
from private_llm_platform.knowledge.chunking import chunk_document


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/knowledge_eval.jsonl"),
    )
    parser.add_argument("--documents", type=Path, default=Path("documents"))
    parser.add_argument("--version", default="2026-11")
    args = parser.parse_args()

    paths = sorted(
        path
        for path in args.documents.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )
    if not paths:
        parser.error("no Markdown or text documents found")

    chunks = [
        chunk
        for path in paths
        for chunk in chunk_document(path, version=args.version)
    ]
    samples = load_evaluation_dataset(args.dataset)
    validate_dataset_evidence(samples, chunks)
    summary = {
        **dataset_summary(samples),
        "document_count": len(paths),
        "chunk_count": len(chunks),
        "version": args.version,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
