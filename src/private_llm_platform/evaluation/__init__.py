"""Evaluation dataset contracts and validation."""

from .dataset import (
    EvaluationSample,
    dataset_summary,
    load_evaluation_dataset,
    validate_dataset_evidence,
)
from .generation import (
    GenerationRecord,
    build_generation_request,
    score_generation_records,
    statement_match,
)
from .retrieval import compute_ranking_metrics, evaluate_retrieval

__all__ = [
    "EvaluationSample",
    "GenerationRecord",
    "build_generation_request",
    "dataset_summary",
    "compute_ranking_metrics",
    "evaluate_retrieval",
    "load_evaluation_dataset",
    "score_generation_records",
    "statement_match",
    "validate_dataset_evidence",
]
