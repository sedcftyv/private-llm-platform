"""Tests for deterministic failure attribution and regression gates."""

import json
from pathlib import Path

from private_llm_platform.evaluation.generation import GenerationRecord
from private_llm_platform.evaluation.regression import (
    RegressionCheck,
    attribute_failures,
    load_regression_checks,
    run_regression_checks,
)

_ROOT = Path(__file__).resolve().parents[1]


def test_threshold_gate_reports_pass_and_fail() -> None:
    retrieval = {"metrics": {"recall": 0.9}}
    generation = {"metrics": {"coverage": 0.8}}
    checks = [
        RegressionCheck(
            name="recall",
            report="retrieval",
            path="metrics.recall",
            operator=">=",
            threshold=0.9,
        ),
        RegressionCheck(
            name="coverage",
            report="generation",
            path="metrics.coverage",
            operator=">=",
            threshold=0.85,
        ),
    ]

    result = run_regression_checks(retrieval, generation, checks)

    assert result["status"] == "FAIL"
    assert result["passed_count"] == 1
    assert result["failed_count"] == 1
    assert result["checks"][1]["name"] == "coverage"


def test_missing_top_five_evidence_is_rerank_failure() -> None:
    retrieval = {
        "samples": [
            {
                "id": "case-001",
                "relevant_chunk_ids": ["gold"],
                "retrieval": {"relevant_chunk_ranks": {"gold": 8}},
                "rerank": {"relevant_chunk_ranks": {"gold": 7}},
            }
        ]
    }
    generation = {
        "samples": [
            {
                "id": "case-001",
                "split": "test",
                "category": "report_generation",
                "should_abstain": False,
                "status_code": 200,
                "success": True,
                "schema_passed": True,
                "required_fact_coverage": 1.0,
                "required_fact_matches": [],
                "forbidden_fact_hit_count": 0,
                "refused": False,
                "citation_present": True,
                "citations_valid": True,
                "citation_recall": 0.0,
            }
        ]
    }
    record = GenerationRecord(
        sample_id="case-001",
        endpoint="/v1/report/generate",
        request={},
        status_code=200,
        response={"evidence": [], "citations": []},
        client_latency_ms=100,
    )

    result = attribute_failures(retrieval, generation, [record])

    assert result["failure_counts"] == {"RERANK_FAILURE": 1}
    assert result["samples"][0]["missing_evidence_chunk_ids"] == ["gold"]


def test_saved_baseline_passes_versioned_regression_policy() -> None:
    retrieval = json.loads(
        (_ROOT / "artifacts/day9/retrieval-evaluation.json").read_text()
    )
    generation = json.loads(
        (_ROOT / "artifacts/day10/generation-evaluation.json").read_text()
    )
    checks = load_regression_checks(_ROOT / "evals/regression_thresholds.toml")

    result = run_regression_checks(retrieval, generation, checks)

    assert result["status"] == "PASS"
    assert result["failed_count"] == 0
