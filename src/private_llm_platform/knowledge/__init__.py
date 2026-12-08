"""Document ingestion, embedding, and vector retrieval."""

from .chunking import chunk_document
from .embedding import EmbeddingBackend, EmbeddingResult
from .models import DocumentChunk, RerankResult, SearchResult
from .rag import RAG_SYSTEM_PROMPT, build_citations, build_rag_messages
from .reporting import (
    ReportGenerateRequest,
    ReportTemplate,
    StructuredReport,
    build_report_messages,
    build_report_query,
    validate_report,
)
from .reranking import RerankerBackend, rerank_search_results
from .store import FaissKnowledgeBase, KnowledgeBase, LazyFaissKnowledgeBase

__all__ = [
    "DocumentChunk",
    "EmbeddingBackend",
    "EmbeddingResult",
    "FaissKnowledgeBase",
    "KnowledgeBase",
    "LazyFaissKnowledgeBase",
    "RAG_SYSTEM_PROMPT",
    "ReportGenerateRequest",
    "ReportTemplate",
    "RerankResult",
    "RerankerBackend",
    "SearchResult",
    "StructuredReport",
    "build_citations",
    "build_rag_messages",
    "build_report_messages",
    "build_report_query",
    "chunk_document",
    "rerank_search_results",
    "validate_report",
]
