"""Gateway configuration."""

import os
from dataclasses import dataclass
from pathlib import Path


def _positive_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    value = float(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    value = int(raw_value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class GatewaySettings:
    """Runtime settings for the gateway."""

    upstream_base_url: str = "http://127.0.0.1:8000"
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 120.0
    model_registry_path: Path | None = None
    embedding_model_name: str = "bge-small-zh-v1.5"
    embedding_model_path: str = "BAAI/bge-small-zh-v1.5"
    embedding_device: str = "cpu"
    reranker_model_name: str = "bge-reranker-base"
    reranker_model_path: str = "BAAI/bge-reranker-base"
    reranker_device: str = "cpu"
    reranker_max_length: int = 512
    reranker_batch_size: int = 8
    knowledge_base_path: Path = Path("data/knowledge_base")
    rag_model_route: str = "qwen3-fast"
    rag_retrieve_limit: int = 20
    rag_top_n: int = 5
    rag_max_tokens: int = 512
    report_model_route: str = "qwen3-reasoning"
    report_retrieve_limit: int = 20
    report_top_n: int = 5
    report_max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> "GatewaySettings":
        """Load settings from environment variables."""

        return cls(
            upstream_base_url=os.getenv(
                "LLM_UPSTREAM_BASE_URL",
                "http://127.0.0.1:8000",
            ).rstrip("/"),
            connect_timeout_seconds=_positive_float(
                "LLM_UPSTREAM_CONNECT_TIMEOUT_SECONDS",
                5.0,
            ),
            read_timeout_seconds=_positive_float(
                "LLM_UPSTREAM_READ_TIMEOUT_SECONDS",
                120.0,
            ),
            model_registry_path=(
                Path(path)
                if (path := os.getenv("LLM_MODEL_REGISTRY_PATH"))
                else None
            ),
            embedding_model_name=os.getenv(
                "EMBEDDING_MODEL_NAME",
                "bge-small-zh-v1.5",
            ),
            embedding_model_path=os.getenv(
                "EMBEDDING_MODEL_PATH",
                "BAAI/bge-small-zh-v1.5",
            ),
            embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
            reranker_model_name=os.getenv(
                "RERANKER_MODEL_NAME",
                "bge-reranker-base",
            ),
            reranker_model_path=os.getenv(
                "RERANKER_MODEL_PATH",
                "BAAI/bge-reranker-base",
            ),
            reranker_device=os.getenv("RERANKER_DEVICE", "cpu"),
            reranker_max_length=_positive_int("RERANKER_MAX_LENGTH", 512),
            reranker_batch_size=_positive_int("RERANKER_BATCH_SIZE", 8),
            knowledge_base_path=Path(
                os.getenv("KNOWLEDGE_BASE_PATH", "data/knowledge_base")
            ),
            rag_model_route=os.getenv("RAG_MODEL_ROUTE", "qwen3-fast"),
            rag_retrieve_limit=_positive_int("RAG_RETRIEVE_LIMIT", 20),
            rag_top_n=_positive_int("RAG_TOP_N", 5),
            rag_max_tokens=_positive_int("RAG_MAX_TOKENS", 512),
            report_model_route=os.getenv(
                "REPORT_MODEL_ROUTE",
                "qwen3-reasoning",
            ),
            report_retrieve_limit=_positive_int("REPORT_RETRIEVE_LIMIT", 20),
            report_top_n=_positive_int("REPORT_TOP_N", 5),
            report_max_tokens=_positive_int("REPORT_MAX_TOKENS", 1024),
        )
