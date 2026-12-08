"""Evaluation dataset contracts and validation."""

from .dataset import (
    EvaluationSample,
    dataset_summary,
    load_evaluation_dataset,
    validate_dataset_evidence,
)
from .retrieval import compute_ranking_metrics, evaluate_retrieval

__all__ = [
    "EvaluationSample",
    "dataset_summary",
    "compute_ranking_metrics",
    "evaluate_retrieval",
    "load_evaluation_dataset",
    "validate_dataset_evidence",
]
