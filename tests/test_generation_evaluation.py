"""Tests for deterministic generation response scoring."""

from private_llm_platform.evaluation.dataset import EvaluationSample
from private_llm_platform.evaluation.generation import (
    GenerationRecord,
    build_generation_request,
    score_generation_records,
    statement_match,
)


def _sample(*, abstain: bool = False) -> EvaluationSample:
    return EvaluationSample(
        id="case-002" if abstain else "case-001",
        split="dev",
        category="unanswerable" if abstain else "single_document_fact",
        question="制度怎么规定？",
        reference_answer=(
            "根据当前资料无法确定。" if abstain else "需要书面说明和两级审批。"
        ),
        relevant_document_ids=[] if abstain else ["travel-policy"],
        relevant_chunk_ids=[] if abstain else ["travel-policy-1"],
        required_facts=[] if abstain else ["提交书面情况说明", "两级负责人审批"],
        forbidden_facts=["超标自动报销"],
        should_abstain=abstain,
    )


def _record(sample_id: str, answer: str) -> GenerationRecord:
    return GenerationRecord(
        sample_id=sample_id,
        endpoint="/v1/knowledge/chat",
        request={"query": "制度怎么规定？"},
        status_code=200,
        response={
            "answer": answer,
            "citations": [
                {
                    "chunk_id": "travel-policy-1",
                    "document_id": "travel-policy",
                }
            ],
            "usage": {},
            "latency_ms": {},
        },
        client_latency_ms=100,
    )


def test_statement_match_handles_normalized_chinese_paraphrase() -> None:
    matched, score, clause = statement_match(
        "部门负责人和财务负责人审批",
        "超标时，应由部门负责人及财务负责人审批。",
    )

    assert matched is True
    assert score >= 0.62
    assert clause == "超标时，应由部门负责人及财务负责人审批"


def test_forbidden_fact_does_not_match_a_negated_claim() -> None:
    sample = _sample()
    report = score_generation_records(
        [sample],
        [
            _record(
                sample.id,
                "应提交书面情况说明并经过两级负责人审批，超标不能自动报销。[1]",
            )
        ],
    )

    scored = report["samples"][0]
    assert scored["forbidden_fact_hit_count"] == 0


def test_forbidden_fact_does_not_confuse_ten_and_fifteen_days() -> None:
    sample = _sample()
    sample.forbidden_facts = ["十个工作日内"]
    report = score_generation_records(
        [sample],
        [
            _record(
                sample.id,
                "应提交书面情况说明并经过两级负责人审批，十五个工作日内办理。[1]",
            )
        ],
    )

    assert report["metrics"]["forbidden_fact_hit_count"] == 0


def test_abstention_accepts_controlled_refusal_paraphrase() -> None:
    sample = _sample(abstain=True)
    report = score_generation_records(
        [sample],
        [_record(sample.id, "根据提供的资料，无法确定具体要求。")],
    )

    assert report["metrics"]["abstention_accuracy"] == 1.0


def test_scores_facts_citations_and_abstention() -> None:
    answerable = _sample()
    abstention = _sample(abstain=True)
    report = score_generation_records(
        [answerable, abstention],
        [
            _record(
                answerable.id,
                "应提交书面情况说明，并经过两级负责人审批。[1]",
            ),
            _record(abstention.id, "根据当前资料无法确定。"),
        ],
    )

    assert report["metrics"]["request_success_rate"] == 1.0
    assert report["metrics"]["required_fact_coverage_micro"] == 1.0
    assert report["metrics"]["citation_presence_rate"] == 1.0
    assert report["metrics"]["citation_precision_macro"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 1.0
    assert report["metrics"]["forbidden_fact_hit_count"] == 0


def test_builds_document_scoped_report_request() -> None:
    sample = EvaluationSample(
        id="case-038",
        split="test",
        category="report_generation",
        question="生成制度报告。",
        reference_answer="报告。",
        relevant_document_ids=["travel-policy"],
        relevant_chunk_ids=["travel-policy-1"],
        required_facts=["报销时限"],
        forbidden_facts=[],
        should_abstain=False,
    )

    endpoint, payload = build_generation_request(sample)

    assert endpoint == "/v1/report/generate"
    assert payload["document_ids"] == ["travel-policy"]
    assert payload["template"]["title"] == "case-038 制度评测报告"
