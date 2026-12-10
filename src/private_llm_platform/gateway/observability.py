"""Prometheus metrics and privacy-safe structured request logs."""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

KNOWN_ENDPOINTS = frozenset(
    {
        "/health",
        "/ready",
        "/metrics",
        "/v1/models",
        "/v1/embeddings",
        "/v1/rerank",
        "/v1/knowledge/chat",
        "/v1/report/generate",
        "/v1/chat/completions",
    }
)


@dataclass(slots=True)
class RequestObservation:
    """Low-cardinality and content-free fields collected for one request."""

    request_id: str
    endpoint: str
    route: str = "unresolved"
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    retrieved_chunks: int = 0
    selected_chunks: int = 0
    citation_count: int = 0
    retries: int = 0
    output_validation_failures: int = 0
    empty_retrieval: bool = False
    failure_type: str | None = None


class GatewayMetrics:
    """Application-local Prometheus collectors with bounded label values."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "llm_gateway_requests_total",
            "Gateway requests by endpoint and status code.",
            ("endpoint", "method", "status_code"),
            registry=self.registry,
        )
        self.errors = Counter(
            "llm_gateway_request_errors_total",
            "Gateway request errors by endpoint and stable error code.",
            ("endpoint", "error_code"),
            registry=self.registry,
        )
        self.duration = Histogram(
            "llm_gateway_request_duration_seconds",
            "End-to-end gateway request duration.",
            ("endpoint",),
            registry=self.registry,
        )
        self.active = Gauge(
            "llm_gateway_active_requests",
            "Requests currently executing in the gateway.",
            ("endpoint",),
            registry=self.registry,
        )
        self.input_tokens = Counter(
            "llm_gateway_input_tokens_total",
            "Input tokens reported by generation or embedding backends.",
            ("endpoint", "route"),
            registry=self.registry,
        )
        self.output_tokens = Counter(
            "llm_gateway_output_tokens_total",
            "Output tokens reported by generation backends.",
            ("endpoint", "route"),
            registry=self.registry,
        )
        self.routes = Counter(
            "llm_gateway_route_total",
            "Requests dispatched to a bounded logical route.",
            ("endpoint", "route"),
            registry=self.registry,
        )
        self.retries = Counter(
            "llm_gateway_retries_total",
            "Controlled gateway retries by endpoint and route.",
            ("endpoint", "route"),
            registry=self.registry,
        )
        self.retrieval_duration = Histogram(
            "rag_retrieval_duration_seconds",
            "Vector retrieval duration for grounded endpoints.",
            ("endpoint",),
            registry=self.registry,
        )
        self.rerank_duration = Histogram(
            "rag_rerank_duration_seconds",
            "Cross-encoder reranking duration for grounded endpoints.",
            ("endpoint",),
            registry=self.registry,
        )
        self.empty_retrieval = Counter(
            "rag_empty_retrieval_total",
            "Grounded requests that produced no evidence.",
            ("endpoint",),
            registry=self.registry,
        )
        self.citations = Histogram(
            "rag_citations_per_response",
            "Citations returned by grounded endpoints.",
            ("endpoint",),
            buckets=(0, 1, 2, 3, 5, 10, 20),
            registry=self.registry,
        )
        self.validation_failures = Counter(
            "rag_output_validation_failures_total",
            "Generated outputs rejected by schema validation.",
            ("endpoint", "route"),
            registry=self.registry,
        )

    def start(self, endpoint: str) -> None:
        self.active.labels(endpoint=endpoint).inc()

    def finish(
        self,
        observation: RequestObservation,
        *,
        method: str,
        status_code: int,
        total_ms: float,
    ) -> None:
        """Record one completed request without user-controlled labels."""

        endpoint = observation.endpoint
        route = observation.route
        self.active.labels(endpoint=endpoint).dec()
        self.requests.labels(
            endpoint=endpoint,
            method=method,
            status_code=str(status_code),
        ).inc()
        self.duration.labels(endpoint=endpoint).observe(total_ms / 1000)
        if observation.failure_type:
            self.errors.labels(
                endpoint=endpoint,
                error_code=observation.failure_type,
            ).inc()
        if route != "unresolved":
            self.routes.labels(endpoint=endpoint, route=route).inc()
            self.input_tokens.labels(endpoint=endpoint, route=route).inc(
                observation.input_tokens
            )
            self.output_tokens.labels(endpoint=endpoint, route=route).inc(
                observation.output_tokens
            )
            self.retries.labels(endpoint=endpoint, route=route).inc(
                observation.retries
            )
            self.validation_failures.labels(endpoint=endpoint, route=route).inc(
                observation.output_validation_failures
            )
        if endpoint in {"/v1/knowledge/chat", "/v1/report/generate"}:
            self.retrieval_duration.labels(endpoint=endpoint).observe(
                observation.retrieval_ms / 1000
            )
            self.rerank_duration.labels(endpoint=endpoint).observe(
                observation.rerank_ms / 1000
            )
            self.citations.labels(endpoint=endpoint).observe(
                observation.citation_count
            )
            if observation.empty_retrieval:
                self.empty_retrieval.labels(endpoint=endpoint).inc()


def normalize_endpoint(path: str) -> str:
    """Prevent arbitrary request paths from becoming metric label values."""

    return path if path in KNOWN_ENDPOINTS else "other"


def emit_request_log(
    logger: logging.Logger,
    observation: RequestObservation,
    *,
    status_code: int,
    total_ms: float,
) -> None:
    """Emit one JSON object without prompts, answers, keys, or document text."""

    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": observation.request_id,
        "endpoint": observation.endpoint,
        "route": observation.route,
        "status": "success" if status_code < 400 else "error",
        "status_code": status_code,
        "input_tokens": observation.input_tokens,
        "output_tokens": observation.output_tokens,
        "retrieval_ms": round(observation.retrieval_ms, 2),
        "rerank_ms": round(observation.rerank_ms, 2),
        "generation_ms": round(observation.generation_ms, 2),
        "total_ms": round(total_ms, 2),
        "retrieved_chunks": observation.retrieved_chunks,
        "selected_chunks": observation.selected_chunks,
        "citation_count": observation.citation_count,
        "retry_count": observation.retries,
        "failure_type": observation.failure_type,
    }
    logger.info(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
