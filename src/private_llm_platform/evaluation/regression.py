"""Failure attribution and threshold-based regression gates."""

import math
import operator
import tomllib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from private_llm_platform.evaluation.generation import GenerationRecord

FailureType = Literal[
    "RETRIEVAL_MISS",
    "RERANK_FAILURE",
    "KNOWLEDGE_MISSING",
    "CONTEXT_INSUFFICIENT",
    "HALLUCINATION",
    "CITATION_ERROR",
    "FORMAT_ERROR",
    "TIMEOUT",
    "BACKEND_ERROR",
    "GENERATION_OMISSION",
]


class RegressionCheck(BaseModel):
    """One versioned metric threshold in the regression policy."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    report: Literal["retrieval", "generation"]
    path: str = Field(min_length=1)
    operator: Literal[">=", "<=", "=="]
    threshold: float


def load_regression_checks(path: Path) -> list[RegressionCheck]:
    """Load and validate a TOML regression policy."""

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    raw_checks = data.get("checks")
    if not isinstance(raw_checks, list) or not raw_checks:
        raise ValueError("regression policy must contain at least one check")
    checks = [RegressionCheck.model_validate(item) for item in raw_checks]
    names = [check.name for check in checks]
    if len(set(names)) != len(names):
        raise ValueError("regression check names must be unique")
    return checks


def run_regression_checks(
    retrieval_report: Mapping[str, Any],
    generation_report: Mapping[str, Any],
    checks: Sequence[RegressionCheck],
) -> dict[str, Any]:
    """Evaluate every threshold and return a CI-friendly gate result."""

    reports = {
        "retrieval": retrieval_report,
        "generation": generation_report,
    }
    evaluated = []
    for check in checks:
        actual = _resolve_number(reports[check.report], check.path)
        passed = _compare(actual, check.operator, check.threshold)
        evaluated.append(
            {
                "name": check.name,
                "report": check.report,
                "path": check.path,
                "operator": check.operator,
                "threshold": check.threshold,
                "actual": actual,
                "passed": passed,
            }
        )
    failed = [item for item in evaluated if not item["passed"]]
    return {
        "status": "PASS" if not failed else "FAIL",
        "check_count": len(evaluated),
        "passed_count": len(evaluated) - len(failed),
        "failed_count": len(failed),
        "checks": evaluated,
    }


def attribute_failures(
    retrieval_report: Mapping[str, Any],
    generation_report: Mapping[str, Any],
    records: Sequence[GenerationRecord],
    *,
    rerank_top_n: int = 5,
) -> dict[str, Any]:
    """Assign one deterministic primary cause to each failed sample."""

    retrieval_by_id = {
        sample["id"]: sample for sample in retrieval_report.get("samples", [])
    }
    generation_samples = generation_report.get("samples")
    if not isinstance(generation_samples, list):
        raise ValueError("generation report samples must be a list")
    record_by_id = {record.sample_id: record for record in records}
    if len(record_by_id) != len(records):
        raise ValueError("generation records contain duplicate sample IDs")
    generation_ids = {sample["id"] for sample in generation_samples}
    if generation_ids != record_by_id.keys():
        raise ValueError("generation report and response record IDs disagree")

    attributed = []
    for sample in generation_samples:
        sample_id = sample["id"]
        retrieval_sample = retrieval_by_id.get(sample_id)
        attributed.append(
            _attribute_sample(
                sample,
                retrieval_sample,
                record_by_id[sample_id],
                rerank_top_n=rerank_top_n,
            )
        )
    failures = [item for item in attributed if item["primary_failure"]]
    counts = Counter(item["primary_failure"] for item in failures)
    return {
        "sample_count": len(attributed),
        "passed_sample_count": len(attributed) - len(failures),
        "failed_sample_count": len(failures),
        "failure_counts": dict(sorted(counts.items())),
        "samples": attributed,
    }


def _attribute_sample(
    sample: Mapping[str, Any],
    retrieval_sample: Mapping[str, Any] | None,
    record: GenerationRecord,
    *,
    rerank_top_n: int,
) -> dict[str, Any]:
    reasons = _failure_reasons(sample)
    evidence_ids = _evidence_chunk_ids(record)
    missing_required_facts = [
        match["statement"]
        for match in sample["required_fact_matches"]
        if not match["matched"]
    ]
    relevant_ids = (
        set(retrieval_sample["relevant_chunk_ids"])
        if retrieval_sample is not None
        else set()
    )
    missing_evidence = sorted(relevant_ids - evidence_ids)
    primary_failure: FailureType | None = None

    if not sample["success"]:
        primary_failure = _service_failure(record)
    elif not sample["schema_passed"]:
        primary_failure = "FORMAT_ERROR"
    elif sample["should_abstain"]:
        if not sample["refused"] or sample["forbidden_fact_hit_count"]:
            primary_failure = "HALLUCINATION"
    elif sample["forbidden_fact_hit_count"]:
        primary_failure = "HALLUCINATION"
    elif missing_evidence:
        primary_failure = _missing_evidence_failure(
            retrieval_sample,
            missing_evidence,
            rerank_top_n=rerank_top_n,
        )
    elif (
        not sample["citations_valid"]
        or not sample["citation_present"]
        or sample["citation_recall"] < 1
    ):
        primary_failure = "CITATION_ERROR"
    elif sample["required_fact_coverage"] < 1:
        primary_failure = "GENERATION_OMISSION"

    return {
        "id": sample["id"],
        "split": sample["split"],
        "category": sample["category"],
        "passed": primary_failure is None,
        "primary_failure": primary_failure,
        "reasons": reasons,
        "missing_required_facts": missing_required_facts,
        "missing_evidence_chunk_ids": missing_evidence,
        "required_fact_coverage": sample["required_fact_coverage"],
        "citation_recall": sample["citation_recall"],
        "status_code": sample["status_code"],
    }


def _failure_reasons(sample: Mapping[str, Any]) -> list[str]:
    reasons = []
    if not sample["success"]:
        reasons.append("request_failed")
    if not sample["schema_passed"]:
        reasons.append("schema_failed")
    if sample["should_abstain"] and not sample["refused"]:
        reasons.append("expected_refusal_missing")
    if sample["required_fact_coverage"] < 1 and not sample["should_abstain"]:
        reasons.append("required_facts_missing")
    if sample["forbidden_fact_hit_count"]:
        reasons.append("forbidden_fact_detected")
    if not sample["citation_present"] and not sample["should_abstain"]:
        reasons.append("citation_missing")
    if not sample["citations_valid"] and not sample["should_abstain"]:
        reasons.append("citation_invalid")
    if sample["citation_recall"] < 1 and not sample["should_abstain"]:
        reasons.append("gold_citation_missing")
    return reasons


def _missing_evidence_failure(
    retrieval_sample: Mapping[str, Any] | None,
    missing_ids: Sequence[str],
    *,
    rerank_top_n: int,
) -> FailureType:
    if retrieval_sample is None:
        return "CONTEXT_INSUFFICIENT"
    retrieval_ranks = retrieval_sample["retrieval"]["relevant_chunk_ranks"]
    rerank_ranks = retrieval_sample["rerank"]["relevant_chunk_ranks"]
    if any(retrieval_ranks.get(chunk_id) is None for chunk_id in missing_ids):
        return "RETRIEVAL_MISS"
    if any(
        rerank_ranks.get(chunk_id) is None
        or rerank_ranks[chunk_id] > rerank_top_n
        for chunk_id in missing_ids
    ):
        return "RERANK_FAILURE"
    return "CONTEXT_INSUFFICIENT"


def _service_failure(record: GenerationRecord) -> FailureType:
    error = (record.error or "").lower()
    if record.status_code in {408, 504} or "timeout" in error:
        return "TIMEOUT"
    return "BACKEND_ERROR"


def _evidence_chunk_ids(record: GenerationRecord) -> set[str]:
    response = record.response or {}
    evidence = response.get("evidence", response.get("citations"))
    if not isinstance(evidence, list):
        return set()
    return {
        item["chunk_id"]
        for item in evidence
        if isinstance(item, dict) and isinstance(item.get("chunk_id"), str)
    }


def _resolve_number(report: Mapping[str, Any], path: str) -> float:
    value: Any = report
    for component in path.split("."):
        if not isinstance(value, Mapping) or component not in value:
            raise ValueError(f"metric path does not exist: {path}")
        value = value[component]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"metric path is not numeric: {path}")
    if not math.isfinite(value):
        raise ValueError(f"metric value is not finite: {path}")
    return float(value)


def _compare(actual: float, operation: str, threshold: float) -> bool:
    comparisons: dict[str, Callable[[float, float], bool]] = {
        ">=": operator.ge,
        "<=": operator.le,
        "==": lambda left, right: math.isclose(left, right, abs_tol=1e-9),
    }
    return comparisons[operation](actual, threshold)
