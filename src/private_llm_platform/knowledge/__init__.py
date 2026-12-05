"""Document ingestion, embedding, and vector retrieval."""

from .chunking import chunk_document
from .embedding import EmbeddingBackend, EmbeddingResult
from .models import DocumentChunk, RerankResult, SearchResult
from .reranking import RerankerBackend, rerank_search_results
from .store import FaissKnowledgeBase

__all__ = [
    "DocumentChunk",
    "EmbeddingBackend",
    "EmbeddingResult",
    "FaissKnowledgeBase",
    "RerankResult",
    "RerankerBackend",
    "SearchResult",
    "chunk_document",
    "rerank_search_results",
]
