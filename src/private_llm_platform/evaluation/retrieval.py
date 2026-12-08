"""Offline retrieval and reranking evaluation with evidence labels."""

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from private_llm_platform.evaluation.dataset import EvaluationSample
from private_llm_platform.knowledge.models import RerankResult, SearchResult
from private_llm_platform.knowledge.reranking import (
    RerankerBackend,
    rerank_search_results,
)
from private_llm_platform.knowledge.store import KnowledgeBase


def compute_ranking_metrics(
    ranked_ids: Sequence[str],
    relevant_ids: frozenset[str],
    *,
    cutoffs: Sequence[int] = (1, 5, 20),
) -> dict[str, Any]:
    """Compute binary-relevance recall, reciprocal rank, and NDCG."""

    if not relevant_ids:
        raise ValueError("at least one relevant ID is required")
    normalized_cutoffs = _validate_cutoffs(cutoffs)
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("ranked IDs must not contain duplicates")

    first_relevant_rank = next(
        (
            rank
            for rank, item_id in enumerate(ranked_ids, start=1)
            if item_id in relevant_ids
        ),
        None,
    )
    recall_at: dict[str, float] = {}
    ndcg_at: dict[str, float] = {}
    for cutoff in normalized_cutoffs:
        top_ids = ranked_ids[:cutoff]
        hits = sum(item_id in relevant_ids for item_id in top_ids)
        recall_at[str(cutoff)] = hits / len(relevant_ids)
        dcg = sum(
            1 / math.log2(rank + 1)
            for rank, item_id in enumerate(top_ids, start=1)
            if item_id in relevant_ids
        )
        ideal_hits = min(len(relevant_ids), cutoff)
        ideal_dcg = sum(
            1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
        )
        ndcg_at[str(cutoff)] = dcg / ideal_dcg

    return {
        "recall_at": recall_at,
        "mrr": 0.0 if first_relevant_rank is None else 1 / first_relevant_rank,
        "ndcg_at": ndcg_at,
        "first_relevant_rank": first_relevant_rank,
    }


def evaluate_retrieval(
    samples: Sequence[EvaluationSample],
    knowledge_base: KnowledgeBase,
    reranker: RerankerBackend,
    *,
    retrieve_limit: int = 20,
    rerank_limit: int = 20,
    cutoffs: Sequence[int] = (1, 5, 20),
) -> dict[str, Any]:
    """Evaluate vector retrieval and reranking on answerable samples."""

    normalized_cutoffs = _validate_cutoffs(cutoffs)
    if retrieve_limit < max(normalized_cutoffs):
        raise ValueError("retrieve limit must cover the largest cutoff")
    if rerank_limit < max(normalized_cutoffs):
        raise ValueError("rerank limit must cover the largest cutoff")
    if rerank_limit > retrieve_limit:
        raise ValueError("rerank limit must not exceed retrieve limit")

    answerable = [sample for sample in samples if not sample.should_abstain]
    if not answerable:
        raise ValueError("at least one answerable sample is required")

    sample_results = [
        _evaluate_sample(
            sample,
            knowledge_base,
            reranker,
            retrieve_limit=retrieve_limit,
            rerank_limit=rerank_limit,
            cutoffs=normalized_cutoffs,
        )
        for sample in answerable
    ]
    results_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in sample_results:
        results_by_split[result["split"]].append(result)

    return {
        "sample_count": len(samples),
        "evaluated_count": len(answerable),
        "excluded_abstention_count": len(samples) - len(answerable),
        "retrieve_limit": retrieve_limit,
        "rerank_limit": rerank_limit,
        "cutoffs": list(normalized_cutoffs),
        "overall": _aggregate_results(sample_results, normalized_cutoffs),
        "by_split": {
            split: _aggregate_results(results, normalized_cutoffs)
            for split, results in sorted(results_by_split.items())
        },
        "samples": sample_results,
    }


def _evaluate_sample(
    sample: EvaluationSample,
    knowledge_base: KnowledgeBase,
    reranker: RerankerBackend,
    *,
    retrieve_limit: int,
    rerank_limit: int,
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    candidates = knowledge_base.search(sample.question, limit=retrieve_limit)
    reranked = rerank_search_results(
        sample.question,
        candidates,
        reranker,
        limit=rerank_limit,
    )
    relevant_chunks = frozenset(sample.relevant_chunk_ids)
    relevant_documents = frozenset(sample.relevant_document_ids)
    retrieval_chunk_ids = [result.chunk.chunk_id for result in candidates]
    rerank_chunk_ids = [result.chunk.chunk_id for result in reranked]
    retrieval_metrics = compute_ranking_metrics(
        retrieval_chunk_ids,
        relevant_chunks,
        cutoffs=cutoffs,
    )
    rerank_metrics = compute_ranking_metrics(
        rerank_chunk_ids,
        relevant_chunks,
        cutoffs=cutoffs,
    )
    retrieval_document_ids = _unique_document_ids(candidates)
    rerank_document_ids = _unique_document_ids(reranked)
    retrieval_document_metrics = compute_ranking_metrics(
        retrieval_document_ids,
        relevant_documents,
        cutoffs=cutoffs,
    )
    rerank_document_metrics = compute_ranking_metrics(
        rerank_document_ids,
        relevant_documents,
        cutoffs=cutoffs,
    )

    return {
        "id": sample.id,
        "split": sample.split,
        "category": sample.category,
        "question": sample.question,
        "relevant_chunk_ids": sample.relevant_chunk_ids,
        "relevant_document_ids": sample.relevant_document_ids,
        "retrieval": {
            **retrieval_metrics,
            "first_relevant_document_rank": retrieval_document_metrics[
                "first_relevant_rank"
            ],
            "ranked_chunk_ids": retrieval_chunk_ids,
            "relevant_chunk_ranks": _relevant_ranks(
                retrieval_chunk_ids,
                sample.relevant_chunk_ids,
            ),
        },
        "rerank": {
            **rerank_metrics,
            "first_relevant_document_rank": rerank_document_metrics[
                "first_relevant_rank"
            ],
            "ranked_chunk_ids": rerank_chunk_ids,
            "relevant_chunk_ranks": _relevant_ranks(
                rerank_chunk_ids,
                sample.relevant_chunk_ids,
            ),
        },
        "empty_retrieval": not candidates,
    }


def _aggregate_results(
    results: Sequence[dict[str, Any]],
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    retrieval = _aggregate_stage(results, "retrieval", cutoffs)
    rerank = _aggregate_stage(results, "rerank", cutoffs)
    return {
        "evaluated_count": len(results),
        "retrieval": retrieval,
        "rerank": rerank,
        "delta": {
            "recall_at": {
                str(cutoff): _rounded(
                    rerank["recall_at"][str(cutoff)]
                    - retrieval["recall_at"][str(cutoff)]
                )
                for cutoff in cutoffs
            },
            "mrr": _rounded(rerank["mrr"] - retrieval["mrr"]),
            "ndcg_at": {
                str(cutoff): _rounded(
                    rerank["ndcg_at"][str(cutoff)]
                    - retrieval["ndcg_at"][str(cutoff)]
                )
                for cutoff in cutoffs
            },
        },
        "empty_retrieval_rate": _mean(
            [float(result["empty_retrieval"]) for result in results]
        ),
    }


def _aggregate_stage(
    results: Sequence[dict[str, Any]],
    stage: str,
    cutoffs: tuple[int, ...],
) -> dict[str, Any]:
    return {
        "recall_at": {
            str(cutoff): _mean(
                [result[stage]["recall_at"][str(cutoff)] for result in results]
            )
            for cutoff in cutoffs
        },
        "mrr": _mean([result[stage]["mrr"] for result in results]),
        "ndcg_at": {
            str(cutoff): _mean(
                [result[stage]["ndcg_at"][str(cutoff)] for result in results]
            )
            for cutoff in cutoffs
        },
        "document_mrr": _mean(
            [
                _reciprocal_rank(result[stage]["first_relevant_document_rank"])
                for result in results
            ]
        ),
        "top_5_hit_rate": _mean(
            [
                float(
                    result[stage]["first_relevant_rank"] is not None
                    and result[stage]["first_relevant_rank"] <= 5
                )
                for result in results
            ]
        ),
    }


def _unique_document_ids(
    results: Sequence[SearchResult | RerankResult],
) -> list[str]:
    return list(dict.fromkeys(result.chunk.document_id for result in results))


def _relevant_ranks(
    ranked_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> dict[str, int | None]:
    ranks = {item_id: rank for rank, item_id in enumerate(ranked_ids, start=1)}
    return {item_id: ranks.get(item_id) for item_id in relevant_ids}


def _validate_cutoffs(cutoffs: Sequence[int]) -> tuple[int, ...]:
    normalized = tuple(cutoffs)
    if not normalized or any(cutoff <= 0 for cutoff in normalized):
        raise ValueError("cutoffs must contain positive integers")
    if tuple(sorted(set(normalized))) != normalized:
        raise ValueError("cutoffs must be unique and increasing")
    return normalized


def _reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1 / rank


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return _rounded(sum(values) / len(values))


def _rounded(value: float) -> float:
    return round(value, 6)
