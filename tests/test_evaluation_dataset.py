"""Tests for evaluation sample contracts and evidence validation."""

import json
from pathlib import Path

import pytest

from private_llm_platform.evaluation.dataset import (
    dataset_summary,
    load_evaluation_dataset,
    validate_dataset_evidence,
)
from private_llm_platform.knowledge.models import DocumentChunk


def _chunk(chunk_id: str = "travel-policy-001") -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="travel-policy",
        document_title="差旅报销制度",
        section="住宿费超标处理",
        content="住宿费超标需要说明和审批。",
        source_path="documents/travel_policy.md",
        version="2026-11",
    )


def _answerable() -> dict[str, object]:
    return {
        "id": "case-001",
        "split": "dev",
        "category": "single_document_fact",
        "question": "住宿费超标后怎么办？",
        "reference_answer": "需要说明和审批。",
        "relevant_document_ids": ["travel-policy"],
        "relevant_chunk_ids": ["travel-policy-001"],
        "required_facts": ["提交说明", "完成审批"],
        "forbidden_facts": ["自动报销"],
        "should_abstain": False,
    }


def test_dataset_loads_and_summarizes_answerable_and_abstention_cases(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "eval.jsonl"
    abstention = {
        "id": "case-002",
        "split": "test",
        "category": "unanswerable",
        "question": "公司的股票代码是什么？",
        "reference_answer": "根据当前资料无法确定。",
        "relevant_document_ids": [],
        "relevant_chunk_ids": [],
        "required_facts": [],
        "forbidden_facts": ["编造股票代码"],
        "should_abstain": True,
    }
    records = (_answerable(), abstention)
    dataset.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in records),
        encoding="utf-8",
    )

    samples = load_evaluation_dataset(dataset)
    validate_dataset_evidence(samples, [_chunk()])

    assert dataset_summary(samples) == {
        "sample_count": 2,
        "answerable_count": 1,
        "abstention_count": 1,
        "categories": {
            "single_document_fact": 1,
            "unanswerable": 1,
        },
        "splits": {"dev": 1, "test": 1},
    }


def test_dataset_rejects_duplicate_ids_and_unknown_evidence(tmp_path: Path) -> None:
    dataset = tmp_path / "eval.jsonl"
    encoded = json.dumps(_answerable(), ensure_ascii=False)
    dataset.write_text(f"{encoded}\n{encoded}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate evaluation sample ID"):
        load_evaluation_dataset(dataset)

    dataset.write_text(encoded, encoding="utf-8")
    samples = load_evaluation_dataset(dataset)
    with pytest.raises(ValueError, match="unknown chunks"):
        known_document = _chunk(chunk_id="other-chunk")
        validate_dataset_evidence(samples, [known_document])
