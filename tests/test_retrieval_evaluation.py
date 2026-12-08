"""Tests for retrieval and reranking evaluation metrics."""

from collections.abc import Sequence

import pytest

from private_llm_platform.evaluation.dataset import EvaluationSample
from private_llm_platform.evaluation.retrieval import (
    compute_ranking_metrics,
    evaluate_retrieval,
)
from private_llm_platform.knowledge.models import DocumentChunk, SearchResult


class StaticKnowledgeBase:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        document_ids: frozenset[str] | None = None,
    ) -> list[SearchResult]:
        assert query
        assert document_ids is None
        return self._results[:limit]


class StaticReranker:
    model_name = "static-reranker"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        assert query
        return [
            0.9 if document.startswith("relevant") else 0.1
            for document in documents
        ]


def _chunk(chunk_id: str, document_id: str, content: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title=document_id,
        section="section",
        content=content,
        source_path=f"documents/{document_id}.md",
        version="2026-11",
    )


def _sample(*, should_abstain: bool = False) -> EvaluationSample:
    return EvaluationSample(
        id="case-001" if not should_abstain else "case-002",
        split="dev",
        category="single_document_fact" if not should_abstain else "unanswerable",
        question="relevant policy?",
        reference_answer=(
            "answer" if not should_abstain else "根据当前资料无法确定。"
        ),
        relevant_document_ids=[] if should_abstain else ["policy-b"],
        relevant_chunk_ids=[] if should_abstain else ["chunk-b"],
        required_facts=[] if should_abstain else ["fact"],
        forbidden_facts=[],
        should_abstain=should_abstain,
    )


def test_ranking_metrics_use_all_relevant_chunks() -> None:
    metrics = compute_ranking_metrics(
        ["irrelevant", "relevant-a", "other", "relevant-b"],
        frozenset({"relevant-a", "relevant-b"}),
        cutoffs=(1, 2, 4),
    )

    assert metrics["recall_at"] == {"1": 0.0, "2": 0.5, "4": 1.0}
    assert metrics["mrr"] == 0.5
    assert metrics["first_relevant_rank"] == 2
    assert metrics["ndcg_at"]["1"] == 0.0
    assert metrics["ndcg_at"]["4"] == pytest.approx(0.650921, abs=1e-6)


def test_evaluation_reports_rerank_gain_and_excludes_abstentions() -> None:
    irrelevant = _chunk("chunk-a", "policy-a", "irrelevant text")
    relevant = _chunk("chunk-b", "policy-b", "relevant text")
    knowledge_base = StaticKnowledgeBase(
        [
            SearchResult(chunk=irrelevant, score=0.9, rank=1),
            SearchResult(chunk=relevant, score=0.8, rank=2),
        ]
    )

    report = evaluate_retrieval(
        [_sample(), _sample(should_abstain=True)],
        knowledge_base,
        StaticReranker(),
        retrieve_limit=2,
        rerank_limit=2,
        cutoffs=(1, 2),
    )

    assert report["sample_count"] == 2
    assert report["evaluated_count"] == 1
    assert report["excluded_abstention_count"] == 1
    assert report["overall"]["retrieval"]["recall_at"]["1"] == 0.0
    assert report["overall"]["rerank"]["recall_at"]["1"] == 1.0
    assert report["overall"]["delta"]["mrr"] == 0.5
    assert report["samples"][0]["retrieval"]["relevant_chunk_ranks"] == {
        "chunk-b": 2
    }
    assert report["samples"][0]["rerank"]["relevant_chunk_ranks"] == {
        "chunk-b": 1
    }


def test_evaluation_rejects_limits_smaller_than_cutoffs() -> None:
    with pytest.raises(ValueError, match="retrieve limit"):
        evaluate_retrieval(
            [_sample()],
            StaticKnowledgeBase([]),
            StaticReranker(),
            retrieve_limit=1,
            rerank_limit=1,
            cutoffs=(1, 5),
        )
