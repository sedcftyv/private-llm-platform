"""Deterministic scoring for grounded answers and structured reports."""

import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from private_llm_platform.evaluation.dataset import EvaluationSample
from private_llm_platform.knowledge.reporting import StructuredReport

_REFUSAL_PHRASE = "根据当前资料无法确定"
_REFUSAL_MARKERS = (_REFUSAL_PHRASE, "无法确定", "资料不足", "信息不足")
_CITATION_PATTERN = re.compile(r"\[([0-9]+)\]")
_CLAUSE_PATTERN = re.compile(r"[。！？；;\n]+")
_NORMALIZATION_REPLACEMENTS = (
    ("以及", "和"),
    ("并且", "和"),
    ("避免", "不得"),
    ("或者", "或"),
    ("及", "和"),
    ("与", "和"),
    ("必须", "应"),
    ("需要", "应"),
)
_NEGATION_MARKERS = ("不", "无", "非", "禁止", "不得", "不能", "不可")


class GenerationRecord(BaseModel):
    """One saved gateway request and response for offline rescoring."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    endpoint: Literal["/v1/knowledge/chat", "/v1/report/generate"]
    request: dict[str, Any]
    status_code: int = Field(ge=0, le=599)
    response: dict[str, Any] | None = None
    error: str | None = None
    client_latency_ms: float = Field(ge=0)

    @field_validator("sample_id", "error", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


def build_generation_request(
    sample: EvaluationSample,
) -> tuple[str, dict[str, Any]]:
    """Map an evaluation sample to the appropriate live gateway endpoint."""

    if sample.category == "report_generation":
        return (
            "/v1/report/generate",
            {
                "topic": sample.question,
                "template": {
                    "title": f"{sample.id} 制度评测报告",
                    "instructions": (
                        "根据指定制度总结主要规则、合规风险和执行建议，"
                        "所有结论必须有证据支持。"
                    ),
                },
                "document_ids": sample.relevant_document_ids,
            },
        )
    return "/v1/knowledge/chat", {"query": sample.question}


def statement_match(
    statement: str,
    text: str,
    *,
    threshold: float = 0.62,
    character_recall: bool = True,
) -> tuple[bool, float, str | None]:
    """Match one labeled statement against answer clauses deterministically."""

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    normalized_statement = _normalize(statement)
    if not normalized_statement:
        raise ValueError("statement must not be empty")

    clauses = [clause for clause in _CLAUSE_PATTERN.split(text) if clause.strip()]
    if not clauses:
        clauses = [text]
    best_score = 0.0
    best_clause: str | None = None
    for clause in clauses:
        normalized_clause = _normalize(clause)
        if not normalized_clause:
            continue
        score = _statement_similarity(
            normalized_statement,
            normalized_clause,
            character_recall=character_recall,
        )
        if score > best_score:
            best_score = score
            best_clause = clause.strip()
    return best_score >= threshold, round(best_score, 6), best_clause


def score_generation_records(
    samples: Sequence[EvaluationSample],
    records: Sequence[GenerationRecord],
    *,
    required_threshold: float = 0.62,
    forbidden_threshold: float = 0.9,
) -> dict[str, Any]:
    """Score saved responses and return aggregate and per-sample metrics."""

    sample_by_id = {sample.id: sample for sample in samples}
    if len(sample_by_id) != len(samples):
        raise ValueError("evaluation samples contain duplicate IDs")
    record_by_id = {record.sample_id: record for record in records}
    if len(record_by_id) != len(records):
        raise ValueError("generation records contain duplicate sample IDs")
    missing = sample_by_id.keys() - record_by_id.keys()
    unknown = record_by_id.keys() - sample_by_id.keys()
    if missing or unknown:
        raise ValueError("generation record IDs do not match evaluation samples")

    scored = [
        _score_sample(
            sample,
            record_by_id[sample.id],
            required_threshold=required_threshold,
            forbidden_threshold=forbidden_threshold,
        )
        for sample in samples
    ]
    answerable = [item for item in scored if not item["should_abstain"]]
    abstentions = [item for item in scored if item["should_abstain"]]
    reports = [item for item in scored if item["category"] == "report_generation"]
    required_fact_count = sum(item["required_fact_count"] for item in answerable)
    matched_fact_count = sum(item["matched_required_fact_count"] for item in answerable)
    cited_answerable = [item for item in answerable if item["success"]]

    return {
        "sample_count": len(scored),
        "answerable_count": len(answerable),
        "abstention_count": len(abstentions),
        "report_count": len(reports),
        "required_threshold": required_threshold,
        "forbidden_threshold": forbidden_threshold,
        "metrics": {
            "request_success_rate": _rate(scored, "success"),
            "schema_pass_rate": _rate(scored, "schema_passed"),
            "report_schema_pass_rate": _rate(reports, "schema_passed"),
            "required_fact_coverage_micro": _safe_ratio(
                matched_fact_count,
                required_fact_count,
            ),
            "required_fact_coverage_macro": _mean(
                [item["required_fact_coverage"] for item in answerable]
            ),
            "forbidden_fact_hit_count": sum(
                item["forbidden_fact_hit_count"] for item in scored
            ),
            "forbidden_fact_sample_rate": _mean(
                [
                    float(item["forbidden_fact_hit_count"] > 0)
                    for item in scored
                ]
            ),
            "citation_presence_rate": _rate(
                cited_answerable,
                "citation_present",
            ),
            "citation_validity_rate": _rate(
                cited_answerable,
                "citations_valid",
            ),
            "citation_precision_macro": _mean(
                [item["citation_precision"] for item in cited_answerable]
            ),
            "citation_recall_macro": _mean(
                [item["citation_recall"] for item in cited_answerable]
            ),
            "abstention_accuracy": _rate(abstentions, "refused"),
            "average_client_latency_ms": _mean(
                [item["client_latency_ms"] for item in scored]
            ),
        },
        "samples": scored,
    }


def _score_sample(
    sample: EvaluationSample,
    record: GenerationRecord,
    *,
    required_threshold: float,
    forbidden_threshold: float,
) -> dict[str, Any]:
    success = record.status_code == 200 and record.response is not None
    response = record.response or {}
    answer, schema_passed = _extract_answer(record.endpoint, response)
    success = success and bool(answer)
    schema_passed = success and schema_passed
    citation_ids, citations_valid = _extract_citations(record.endpoint, response)
    cited_document_ids = _cited_document_ids(citation_ids, response)
    required_matches = [
        _match_detail(fact, answer, required_threshold)
        for fact in sample.required_facts
    ]
    _apply_structural_fact_matches(required_matches, cited_document_ids)
    forbidden_matches = [
        _match_detail(
            fact,
            answer,
            forbidden_threshold,
            suppress_negated=True,
            character_recall=False,
        )
        for fact in sample.forbidden_facts
    ]
    matched_required_count = sum(item["matched"] for item in required_matches)
    forbidden_hit_count = sum(item["matched"] for item in forbidden_matches)
    relevant_chunks = set(sample.relevant_chunk_ids)
    cited_chunks = set(citation_ids)
    citation_precision = _safe_ratio(
        len(cited_chunks & relevant_chunks),
        len(cited_chunks),
    )
    citation_recall = _safe_ratio(
        len(cited_chunks & relevant_chunks),
        len(relevant_chunks),
    )

    return {
        "id": sample.id,
        "split": sample.split,
        "category": sample.category,
        "should_abstain": sample.should_abstain,
        "endpoint": record.endpoint,
        "status_code": record.status_code,
        "success": success,
        "schema_passed": schema_passed,
        "required_fact_count": len(sample.required_facts),
        "matched_required_fact_count": matched_required_count,
        "required_fact_coverage": _safe_ratio(
            matched_required_count,
            len(sample.required_facts),
        ),
        "required_fact_matches": required_matches,
        "forbidden_fact_hit_count": forbidden_hit_count,
        "forbidden_fact_matches": forbidden_matches,
        "refused": any(marker in answer for marker in _REFUSAL_MARKERS),
        "citation_present": bool(citation_ids),
        "citations_valid": citations_valid,
        "cited_chunk_ids": citation_ids,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "client_latency_ms": record.client_latency_ms,
        "error": record.error,
    }


def _extract_answer(endpoint: str, response: dict[str, Any]) -> tuple[str, bool]:
    if endpoint == "/v1/knowledge/chat":
        answer = response.get("answer")
        citations = response.get("citations")
        schema_passed = (
            isinstance(answer, str)
            and bool(answer.strip())
            and isinstance(citations, list)
            and isinstance(response.get("usage"), dict)
            and isinstance(response.get("latency_ms"), dict)
        )
        return (answer.strip() if isinstance(answer, str) else ""), schema_passed

    try:
        report = StructuredReport.model_validate(
            {
                field: response[field]
                for field in StructuredReport.model_fields
            }
        )
        evidence = response["evidence"]
        if not isinstance(evidence, list):
            raise ValueError("report evidence must be a list")
        schema_passed = True
    except (KeyError, TypeError, ValueError):
        return "", False
    answer = "\n".join(
        [
            report.summary,
            *report.findings,
            *report.risks,
            *report.recommendations,
        ]
    )
    return answer, schema_passed


def _extract_citations(
    endpoint: str,
    response: dict[str, Any],
) -> tuple[list[str], bool]:
    if endpoint == "/v1/knowledge/chat":
        answer = response.get("answer")
        evidence = response.get("citations")
        if not isinstance(answer, str) or not isinstance(evidence, list):
            return [], False
        indexes = [int(value) for value in _CITATION_PATTERN.findall(answer)]
        unique_indexes = list(dict.fromkeys(indexes))
        valid = all(1 <= index <= len(evidence) for index in unique_indexes)
        chunk_ids = []
        for index in unique_indexes:
            if not 1 <= index <= len(evidence):
                continue
            chunk_id = evidence[index - 1].get("chunk_id")
            if not isinstance(chunk_id, str):
                valid = False
                continue
            chunk_ids.append(chunk_id)
        return chunk_ids, valid

    citations = response.get("citations")
    evidence = response.get("evidence")
    if not isinstance(citations, list) or not isinstance(evidence, list):
        return [], False
    if not all(isinstance(chunk_id, str) for chunk_id in citations):
        return [], False
    evidence_ids = {
        item.get("chunk_id")
        for item in evidence
        if isinstance(item, dict) and isinstance(item.get("chunk_id"), str)
    }
    return list(dict.fromkeys(citations)), set(citations).issubset(evidence_ids)


def _match_detail(
    statement: str,
    text: str,
    threshold: float,
    *,
    suppress_negated: bool = False,
    character_recall: bool = True,
) -> dict[str, Any]:
    matched, score, clause = statement_match(
        statement,
        text,
        threshold=threshold,
        character_recall=character_recall,
    )
    negated = bool(
        suppress_negated
        and matched
        and clause is not None
        and _negates_statement(statement, clause)
    )
    return {
        "statement": statement,
        "matched": matched and not negated,
        "score": score,
        "matched_clause": clause,
        "negated_match_suppressed": negated,
    }


def _normalize(text: str) -> str:
    normalized = text.lower()
    for source, target in _NORMALIZATION_REPLACEMENTS:
        normalized = normalized.replace(source, target)
    return "".join(character for character in normalized if character.isalnum())


def _statement_similarity(
    statement: str,
    clause: str,
    *,
    character_recall: bool,
) -> float:
    if statement in clause:
        return 1.0
    sequence_score = SequenceMatcher(None, statement, clause).ratio()
    if not character_recall:
        return sequence_score
    statement_characters = set(statement)
    character_recall = len(statement_characters & set(clause)) / len(
        statement_characters
    )
    return max(sequence_score, character_recall)


def _cited_document_ids(
    citation_ids: Sequence[str],
    response: dict[str, Any],
) -> set[str]:
    evidence = response.get("evidence", response.get("citations"))
    if not isinstance(evidence, list):
        return set()
    document_by_chunk = {
        item["chunk_id"]: item["document_id"]
        for item in evidence
        if isinstance(item, dict)
        and isinstance(item.get("chunk_id"), str)
        and isinstance(item.get("document_id"), str)
    }
    return {
        document_by_chunk[chunk_id]
        for chunk_id in citation_ids
        if chunk_id in document_by_chunk
    }


def _apply_structural_fact_matches(
    matches: list[dict[str, Any]],
    cited_document_ids: set[str],
) -> None:
    for match in matches:
        if "引用两份制度" in match["statement"] and len(cited_document_ids) >= 2:
            match.update(
                matched=True,
                score=1.0,
                matched_clause="structured citations cover two documents",
            )


def _negates_statement(statement: str, clause: str) -> bool:
    normalized_statement = _normalize(statement)
    normalized_clause = _normalize(clause)
    statement_has_negation = any(
        marker in normalized_statement for marker in _NEGATION_MARKERS
    )
    if not statement_has_negation and any(
        marker in normalized_clause for marker in _NEGATION_MARKERS
    ):
        return True
    return any(
        f"{prefix}{normalized_statement}" in normalized_clause
        for prefix in ("并非", "不是", "不能", "不得", "不可")
    )


def _rate(items: Sequence[dict[str, Any]], key: str) -> float:
    return _mean([float(item[key]) for item in items])


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 6)


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)
