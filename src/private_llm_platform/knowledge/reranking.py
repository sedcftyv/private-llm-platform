"""Cross-encoder reranking for retrieved document candidates."""

import math
from collections.abc import Sequence
from threading import Lock
from typing import Any, Protocol

from .models import RerankResult, SearchResult


class RerankerBackendError(RuntimeError):
    """Raised when the reranker cannot score a request."""


class RerankerBackend(Protocol):
    """Backend contract shared by the API and retrieval pipeline."""

    @property
    def model_name(self) -> str: ...

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


class TransformersRerankerBackend:
    """Lazy BGE cross-encoder backend with normalized relevance scores."""

    def __init__(
        self,
        model_path: str,
        *,
        model_name: str,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self._model_path = model_path
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._batch_size = batch_size
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not documents:
            raise ValueError("at least one document is required")

        with self._lock:
            tokenizer, model, torch = self._load()
            scores: list[float] = []
            try:
                for start in range(0, len(documents), self._batch_size):
                    batch = documents[start : start + self._batch_size]
                    pairs = [[query, document] for document in batch]
                    inputs = tokenizer(
                        pairs,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                        max_length=self._max_length,
                    )
                    inputs = {
                        name: tensor.to(self._device)
                        for name, tensor in inputs.items()
                    }
                    with torch.inference_mode():
                        logits = model(**inputs, return_dict=True).logits.view(-1)
                        normalized = torch.sigmoid(logits.float()).cpu().tolist()
                    scores.extend(float(score) for score in normalized)
            except Exception as exc:
                raise RerankerBackendError("reranker inference failed") from exc
        return scores

    def _load(self) -> tuple[Any, Any, Any]:
        if self._model is not None:
            return self._tokenizer, self._model, _torch()
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch = _torch()
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self._model_path
            ).to(self._device)
            self._model.eval()
        except Exception as exc:
            raise RerankerBackendError("reranker model could not be loaded") from exc
        return self._tokenizer, self._model, torch


def rerank_search_results(
    query: str,
    candidates: Sequence[SearchResult],
    backend: RerankerBackend,
    *,
    limit: int = 5,
) -> list[RerankResult]:
    """Score retrieval candidates and return a new relevance ordering."""

    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    if not candidates:
        return []

    scores = backend.score(query, [item.chunk.content for item in candidates])
    if len(scores) != len(candidates) or any(
        not math.isfinite(score) for score in scores
    ):
        raise ValueError("reranker backend returned invalid scores")

    indexed = list(zip(candidates, scores, strict=True))
    indexed.sort(key=lambda item: (-item[1], item[0].rank))
    return [
        RerankResult(
            chunk=candidate.chunk,
            retrieval_score=candidate.score,
            rerank_score=score,
            retrieval_rank=candidate.rank,
            rank=rank,
        )
        for rank, (candidate, score) in enumerate(indexed[:limit], start=1)
    ]


def _torch() -> Any:
    import torch

    return torch
