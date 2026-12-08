"""Versioned JSONL contracts for retrieval and generation evaluation."""

from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from private_llm_platform.knowledge.models import DocumentChunk

EvaluationCategory = Literal[
    "single_document_fact",
    "multi_document_synthesis",
    "exact_value",
    "policy_disambiguation",
    "unanswerable",
    "report_generation",
]
EvaluationSplit = Literal["dev", "test"]


class EvaluationSample(BaseModel):
    """One human-authored evaluation case with evidence and fact labels."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^case-[0-9]{3}$")
    split: EvaluationSplit
    category: EvaluationCategory
    question: str = Field(min_length=1, max_length=1000)
    reference_answer: str = Field(min_length=1, max_length=3000)
    relevant_document_ids: list[str] = Field(max_length=10)
    relevant_chunk_ids: list[str] = Field(max_length=20)
    required_facts: list[str] = Field(max_length=20)
    forbidden_facts: list[str] = Field(max_length=20)
    should_abstain: bool

    @field_validator("question", "reference_answer", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator(
        "relevant_document_ids",
        "relevant_chunk_ids",
        "required_facts",
        "forbidden_facts",
    )
    @classmethod
    def validate_string_list(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("evaluation labels must not contain empty strings")
        if len(set(normalized)) != len(normalized):
            raise ValueError("evaluation labels must not contain duplicates")
        return normalized

    @model_validator(mode="after")
    def validate_answerability(self) -> "EvaluationSample":
        if self.should_abstain:
            if self.category != "unanswerable":
                raise ValueError("abstention samples must use unanswerable category")
            if (
                self.relevant_document_ids
                or self.relevant_chunk_ids
                or self.required_facts
            ):
                raise ValueError("abstention samples must not label evidence or facts")
            if "根据当前资料无法确定" not in self.reference_answer:
                raise ValueError("abstention reference must contain the refusal phrase")
        elif not (
            self.relevant_document_ids
            and self.relevant_chunk_ids
            and self.required_facts
        ):
            raise ValueError("answerable samples require evidence and required facts")

        if set(self.required_facts) & set(self.forbidden_facts):
            raise ValueError("required and forbidden facts must not overlap")
        return self


def load_evaluation_dataset(path: Path) -> list[EvaluationSample]:
    """Load JSONL samples and reject malformed lines or duplicate IDs."""

    samples: list[EvaluationSample] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        try:
            sample = EvaluationSample.model_validate_json(raw_line)
        except ValueError as exc:
            message = f"invalid evaluation sample on line {line_number}"
            raise ValueError(message) from exc
        if sample.id in seen_ids:
            raise ValueError(f"duplicate evaluation sample ID: {sample.id}")
        seen_ids.add(sample.id)
        samples.append(sample)

    if not samples:
        raise ValueError("evaluation dataset must not be empty")
    return samples


def validate_dataset_evidence(
    samples: list[EvaluationSample],
    chunks: list[DocumentChunk],
) -> None:
    """Ensure every answerable label resolves to the current document chunks."""

    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    known_document_ids = {chunk.document_id for chunk in chunks}
    for sample in samples:
        unknown_documents = (
            set(sample.relevant_document_ids) - known_document_ids
        )
        if unknown_documents:
            raise ValueError(f"{sample.id} references unknown documents")

        unknown_chunks = set(sample.relevant_chunk_ids) - chunk_by_id.keys()
        if unknown_chunks:
            raise ValueError(f"{sample.id} references unknown chunks")

        chunk_document_ids = {
            chunk_by_id[chunk_id].document_id
            for chunk_id in sample.relevant_chunk_ids
        }
        if chunk_document_ids != set(sample.relevant_document_ids):
            raise ValueError(f"{sample.id} document and chunk labels disagree")


def dataset_summary(samples: list[EvaluationSample]) -> dict[str, Any]:
    """Return deterministic counts for review and artifact generation."""

    categories = Counter(sample.category for sample in samples)
    splits = Counter(sample.split for sample in samples)
    return {
        "sample_count": len(samples),
        "answerable_count": sum(not sample.should_abstain for sample in samples),
        "abstention_count": sum(sample.should_abstain for sample in samples),
        "categories": dict(sorted(categories.items())),
        "splits": dict(sorted(splits.items())),
    }
