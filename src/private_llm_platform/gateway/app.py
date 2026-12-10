"""Gateway for generation, retrieval, grounded answers, and structured reports."""

import base64
import json
import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter, time
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from private_llm_platform.knowledge.embedding import (
    EmbeddingBackend,
    EmbeddingBackendError,
    SentenceTransformerEmbeddingBackend,
)
from private_llm_platform.knowledge.rag import build_citations, build_rag_messages
from private_llm_platform.knowledge.reporting import (
    ReportGenerateRequest,
    build_report_messages,
    build_report_query,
    validate_report,
)
from private_llm_platform.knowledge.reranking import (
    RerankerBackend,
    RerankerBackendError,
    TransformersRerankerBackend,
    rerank_search_results,
)
from private_llm_platform.knowledge.store import KnowledgeBase, LazyFaissKnowledgeBase

from .config import GatewaySettings
from .observability import (
    GatewayMetrics,
    RequestObservation,
    emit_request_log,
    normalize_endpoint,
)
from .routing import ModelRegistry, ModelRoute

_ERROR_CODE_HEADER = "x-internal-error-code"


def _request_id(request: Request) -> str:
    return request.state.request_id


def _observation(request: Request) -> RequestObservation:
    return request.state.observation


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    retryable: bool,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        headers={_ERROR_CODE_HEADER: code},
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
                "retryable": retryable,
            }
        },
    )


def _response_headers(
    response: httpx.Response,
    route: ModelRoute,
) -> dict[str, str]:
    headers = {
        "x-upstream-status": str(response.status_code),
        "x-model-route": route.name,
        "x-model-backend": route.backend,
        "x-upstream-model": route.upstream_model,
        "x-thinking-enabled": str(route.enable_thinking).lower(),
    }
    content_type = response.headers.get("content-type")
    if content_type:
        headers["content-type"] = content_type
    return headers


def create_app(
    settings: GatewaySettings | None = None,
    *,
    upstream_transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    model_registry: ModelRegistry | None = None,
    embedding_backend: EmbeddingBackend | None = None,
    reranker_backend: RerankerBackend | None = None,
    knowledge_base: KnowledgeBase | None = None,
    request_logger: logging.Logger | None = None,
) -> FastAPI:
    """Create a gateway application.

    Args:
        settings: Gateway configuration. Environment variables are used when omitted.
        upstream_transport: Optional HTTPX transport used by tests.
        model_registry: Optional logical model registry used by tests.
        embedding_backend: Optional embedding backend used by tests.
        reranker_backend: Optional reranker backend used by tests.
        knowledge_base: Optional searchable knowledge base used by tests.
        request_logger: Optional logger receiving privacy-safe JSON request logs.

    Returns:
        Configured FastAPI application.
    """

    resolved_settings = settings or GatewaySettings.from_env()
    resolved_registry = model_registry or (
        ModelRegistry.from_file(resolved_settings.model_registry_path)
        if resolved_settings.model_registry_path
        else ModelRegistry.default()
    )
    resolved_embedding_backend = embedding_backend or (
        SentenceTransformerEmbeddingBackend(
            resolved_settings.embedding_model_path,
            model_name=resolved_settings.embedding_model_name,
            device=resolved_settings.embedding_device,
        )
    )
    resolved_reranker_backend = reranker_backend or TransformersRerankerBackend(
        resolved_settings.reranker_model_path,
        model_name=resolved_settings.reranker_model_name,
        device=resolved_settings.reranker_device,
        max_length=resolved_settings.reranker_max_length,
        batch_size=resolved_settings.reranker_batch_size,
    )
    resolved_knowledge_base = knowledge_base or LazyFaissKnowledgeBase(
        resolved_settings.knowledge_base_path,
        resolved_embedding_backend,
    )
    rag_route = resolved_registry.get(resolved_settings.rag_model_route)
    if rag_route is None:
        raise ValueError(
            f"RAG model route {resolved_settings.rag_model_route!r} is not registered"
        )
    report_route = resolved_registry.get(resolved_settings.report_model_route)
    if report_route is None:
        raise ValueError(
            "Report model route "
            f"{resolved_settings.report_model_route!r} is not registered"
        )
    registry_created = int(time())
    gateway_metrics = GatewayMetrics()
    resolved_request_logger = request_logger or logging.getLogger(
        "private_llm_platform.gateway.requests"
    )
    if request_logger is None:
        resolved_request_logger.setLevel(logging.INFO)
        if not resolved_request_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            resolved_request_logger.addHandler(handler)
        resolved_request_logger.propagate = False

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        timeout = httpx.Timeout(
            connect=resolved_settings.connect_timeout_seconds,
            read=resolved_settings.read_timeout_seconds,
            write=resolved_settings.read_timeout_seconds,
            pool=resolved_settings.connect_timeout_seconds,
        )
        async with httpx.AsyncClient(
            base_url=resolved_settings.upstream_base_url,
            timeout=timeout,
            transport=upstream_transport,
        ) as client:
            app.state.upstream_client = client
            yield

    application = FastAPI(
        title="Private LLM Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.report_format_retry_total = 0
    application.state.gateway_metrics = gateway_metrics

    @application.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Response:
        supplied_request_id = request.headers.get("x-request-id")
        request.state.request_id = (
            supplied_request_id
            if supplied_request_id and len(supplied_request_id) <= 128
            else str(uuid4())
        )
        endpoint = normalize_endpoint(request.url.path)
        observation = RequestObservation(
            request_id=request.state.request_id,
            endpoint=endpoint,
        )
        request.state.observation = observation
        started = perf_counter()
        gateway_metrics.start(endpoint)
        try:
            response = await call_next(request)
        except Exception:
            total_ms = (perf_counter() - started) * 1000
            observation.failure_type = "INTERNAL_ERROR"
            gateway_metrics.finish(
                observation,
                method=request.method,
                status_code=500,
                total_ms=total_ms,
            )
            emit_request_log(
                resolved_request_logger,
                observation,
                status_code=500,
                total_ms=total_ms,
            )
            raise
        response.headers["x-request-id"] = request.state.request_id
        error_code = response.headers.get(_ERROR_CODE_HEADER)
        if error_code:
            observation.failure_type = error_code
            del response.headers[_ERROR_CODE_HEADER]
        total_ms = (perf_counter() - started) * 1000
        gateway_metrics.finish(
            observation,
            method=request.method,
            status_code=response.status_code,
            total_ms=total_ms,
        )
        emit_request_log(
            resolved_request_logger,
            observation,
            status_code=response.status_code,
            total_ms=total_ms,
        )
        return response

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=generate_latest(gateway_metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    @application.get("/ready")
    async def ready(request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.upstream_client
        try:
            upstream_response = await client.get("/health")
        except httpx.TimeoutException:
            return _error_response(
                status_code=504,
                code="MODEL_TIMEOUT",
                message="Generation backend health check timed out",
                request_id=_request_id(request),
                retryable=True,
            )
        except httpx.RequestError:
            return _error_response(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message="Generation backend is unavailable",
                request_id=_request_id(request),
                retryable=True,
            )

        if upstream_response.status_code != 200:
            return _error_response(
                status_code=503,
                code="MODEL_NOT_READY",
                message="Generation backend is not ready",
                request_id=_request_id(request),
                retryable=True,
            )
        return JSONResponse({"status": "ready"})

    @application.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        model_names = sorted(
            {
                *resolved_registry.names,
                resolved_embedding_backend.model_name,
                resolved_reranker_backend.model_name,
            }
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": name,
                    "object": "model",
                    "created": registry_created,
                    "owned_by": "private-llm-platform",
                }
                for name in model_names
            ],
        }

    @application.post("/v1/embeddings")
    async def create_embeddings(request: Request) -> Response:
        request_id = _request_id(request)
        observation = _observation(request)
        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be valid JSON",
                request_id=request_id,
                retryable=False,
            )

        if not isinstance(payload, dict):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be a JSON object",
                request_id=request_id,
                retryable=False,
            )

        model = payload.get("model")
        if not isinstance(model, str) or not model:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'model' must be a non-empty string",
                request_id=request_id,
                retryable=False,
            )
        if model != resolved_embedding_backend.model_name:
            return _error_response(
                status_code=404,
                code="MODEL_NOT_FOUND",
                message=f"The model {model!r} does not exist",
                request_id=request_id,
                retryable=False,
            )
        observation.route = resolved_embedding_backend.model_name

        raw_input = payload.get("input")
        if isinstance(raw_input, str):
            inputs = [raw_input]
        elif (
            isinstance(raw_input, list)
            and raw_input
            and len(raw_input) <= 2048
            and all(isinstance(item, str) for item in raw_input)
        ):
            inputs = raw_input
        else:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message=(
                    "Request field 'input' must be a string "
                    "or non-empty string array"
                ),
                request_id=request_id,
                retryable=False,
            )

        if any(not text.strip() for text in inputs):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Embedding inputs must not be empty",
                request_id=request_id,
                retryable=False,
            )

        encoding_format = payload.get("encoding_format", "float")
        if encoding_format not in {"float", "base64"}:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="encoding_format must be 'float' or 'base64'",
                request_id=request_id,
                retryable=False,
            )

        if "user" in payload and not isinstance(payload["user"], str):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'user' must be a string",
                request_id=request_id,
                retryable=False,
            )

        dimensions = payload.get("dimensions")
        if dimensions is not None and (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions <= 0
        ):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'dimensions' must be a positive integer",
                request_id=request_id,
                retryable=False,
            )

        try:
            result = await run_in_threadpool(
                resolved_embedding_backend.encode_documents,
                inputs,
            )
        except EmbeddingBackendError:
            return _error_response(
                status_code=503,
                code="EMBEDDING_UNAVAILABLE",
                message="Embedding backend is unavailable",
                request_id=request_id,
                retryable=True,
            )

        if result.vectors.ndim != 2 or result.vectors.shape[0] != len(inputs):
            return _error_response(
                status_code=503,
                code="EMBEDDING_UNAVAILABLE",
                message="Embedding backend returned an invalid vector batch",
                request_id=request_id,
                retryable=True,
            )

        actual_dimensions = result.vectors.shape[1]
        if dimensions is not None and dimensions != actual_dimensions:
            return _error_response(
                status_code=400,
                code="UNSUPPORTED_DIMENSIONS",
                message=f"This model only supports {actual_dimensions} dimensions",
                request_id=request_id,
                retryable=False,
            )
        observation.input_tokens = result.prompt_tokens

        data: list[dict[str, Any]] = []
        for index, vector in enumerate(result.vectors):
            embedding: list[float] | str
            if encoding_format == "base64":
                embedding = base64.b64encode(
                    vector.astype("<f4", copy=False).tobytes()
                ).decode("ascii")
            else:
                embedding = vector.tolist()
            data.append(
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": embedding,
                }
            )

        return JSONResponse(
            {
                "object": "list",
                "data": data,
                "model": resolved_embedding_backend.model_name,
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "total_tokens": result.prompt_tokens,
                },
            }
        )

    @application.post("/v1/rerank")
    async def create_rerank(request: Request) -> Response:
        request_id = _request_id(request)
        observation = _observation(request)
        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be valid JSON",
                request_id=request_id,
                retryable=False,
            )

        if not isinstance(payload, dict):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be a JSON object",
                request_id=request_id,
                retryable=False,
            )

        model = payload.get("model")
        if not isinstance(model, str) or not model:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'model' must be a non-empty string",
                request_id=request_id,
                retryable=False,
            )
        if model != resolved_reranker_backend.model_name:
            return _error_response(
                status_code=404,
                code="MODEL_NOT_FOUND",
                message=f"The model {model!r} does not exist",
                request_id=request_id,
                retryable=False,
            )
        observation.route = resolved_reranker_backend.model_name

        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'query' must be a non-empty string",
                request_id=request_id,
                retryable=False,
            )

        raw_documents = payload.get("documents")
        if (
            not isinstance(raw_documents, list)
            or not raw_documents
            or len(raw_documents) > 100
        ):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="documents must contain between 1 and 100 items",
                request_id=request_id,
                retryable=False,
            )

        documents: list[str] = []
        response_documents: list[dict[str, Any]] = []
        for item in raw_documents:
            if isinstance(item, str) and item.strip():
                documents.append(item)
                response_documents.append({"text": item})
            elif (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            ):
                documents.append(item["text"])
                response_documents.append(dict(item))
            else:
                return _error_response(
                    status_code=400,
                    code="INVALID_REQUEST",
                    message=(
                        "Each document must be text or an object "
                        "with non-empty text"
                    ),
                    request_id=request_id,
                    retryable=False,
                )

        top_n = payload.get("top_n", len(documents))
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="top_n must be a positive integer",
                request_id=request_id,
                retryable=False,
            )
        top_n = min(top_n, len(documents))
        observation.retrieved_chunks = len(documents)
        observation.selected_chunks = top_n

        return_documents = payload.get("return_documents", False)
        if not isinstance(return_documents, bool):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="return_documents must be a boolean",
                request_id=request_id,
                retryable=False,
            )

        try:
            scores = await run_in_threadpool(
                resolved_reranker_backend.score,
                query,
                documents,
            )
        except RerankerBackendError:
            return _error_response(
                status_code=503,
                code="RERANKER_UNAVAILABLE",
                message="Reranker backend is unavailable",
                request_id=request_id,
                retryable=True,
            )

        if len(scores) != len(documents) or any(
            not math.isfinite(score) for score in scores
        ):
            return _error_response(
                status_code=503,
                code="RERANKER_UNAVAILABLE",
                message="Reranker backend returned invalid scores",
                request_id=request_id,
                retryable=True,
            )

        ranked_indices = sorted(
            range(len(documents)),
            key=lambda index: (-scores[index], index),
        )[:top_n]
        results = []
        for index in ranked_indices:
            item: dict[str, Any] = {
                "index": index,
                "relevance_score": scores[index],
            }
            if return_documents:
                item["document"] = response_documents[index]
            results.append(item)

        return JSONResponse(
            {
                "id": f"rerank-{uuid4()}",
                "model": resolved_reranker_backend.model_name,
                "results": results,
            }
        )

    @application.post("/v1/knowledge/chat")
    async def knowledge_chat(request: Request) -> Response:
        request_id = _request_id(request)
        observation = _observation(request)
        observation.route = rag_route.name
        started = perf_counter()
        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be valid JSON",
                request_id=request_id,
                retryable=False,
            )

        if not isinstance(payload, dict):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be a JSON object",
                request_id=request_id,
                retryable=False,
            )

        query = payload.get("query")
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 4000
        ):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="query must be a non-empty string of at most 4000 characters",
                request_id=request_id,
                retryable=False,
            )

        requested_model = payload.get("model", rag_route.name)
        if requested_model != rag_route.name:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message=f"Knowledge chat only supports model {rag_route.name!r}",
                request_id=request_id,
                retryable=False,
            )
        if payload.get("stream", False) is not False:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Knowledge chat does not support streaming",
                request_id=request_id,
                retryable=False,
            )

        retrieval_started = perf_counter()
        try:
            candidates = await run_in_threadpool(
                resolved_knowledge_base.search,
                query,
                limit=resolved_settings.rag_retrieve_limit,
            )
        except (OSError, RuntimeError, ValueError):
            return _error_response(
                status_code=503,
                code="KNOWLEDGE_BASE_UNAVAILABLE",
                message="Knowledge base is unavailable",
                request_id=request_id,
                retryable=True,
            )
        retrieval_ms = (perf_counter() - retrieval_started) * 1000
        observation.retrieval_ms = retrieval_ms
        observation.retrieved_chunks = len(candidates)

        rerank_started = perf_counter()
        try:
            evidence = await run_in_threadpool(
                rerank_search_results,
                query,
                candidates,
                resolved_reranker_backend,
                limit=resolved_settings.rag_top_n,
            )
        except (RerankerBackendError, ValueError):
            return _error_response(
                status_code=503,
                code="RERANKER_UNAVAILABLE",
                message="Reranker backend is unavailable",
                request_id=request_id,
                retryable=True,
            )
        rerank_ms = (perf_counter() - rerank_started) * 1000
        observation.rerank_ms = rerank_ms
        observation.selected_chunks = len(evidence)

        if not evidence:
            observation.empty_retrieval = True
            total_ms = (perf_counter() - started) * 1000
            return JSONResponse(
                {
                    "request_id": request_id,
                    "answer": "根据当前资料无法确定。",
                    "citations": [],
                    "route": rag_route.name,
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                    "latency_ms": {
                        "retrieval": round(retrieval_ms, 2),
                        "rerank": round(rerank_ms, 2),
                        "generation": 0.0,
                        "total": round(total_ms, 2),
                    },
                }
            )

        generation_payload = rag_route.apply(
            {
                "model": rag_route.name,
                "messages": build_rag_messages(query, evidence),
                "temperature": 0.0,
                "max_tokens": resolved_settings.rag_max_tokens,
                "stream": False,
            }
        )
        client: httpx.AsyncClient = request.app.state.upstream_client
        generation_started = perf_counter()
        try:
            upstream_response = await client.post(
                "/v1/chat/completions",
                json=generation_payload,
                headers={"x-request-id": request_id},
                timeout=httpx.Timeout(
                    rag_route.timeout_seconds,
                    connect=resolved_settings.connect_timeout_seconds,
                ),
            )
        except httpx.TimeoutException:
            return _error_response(
                status_code=504,
                code="MODEL_TIMEOUT",
                message="Knowledge answer generation timed out",
                request_id=request_id,
                retryable=True,
            )
        except httpx.RequestError:
            return _error_response(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message="Generation backend is unavailable",
                request_id=request_id,
                retryable=True,
            )
        generation_ms = (perf_counter() - generation_started) * 1000
        observation.generation_ms = generation_ms

        if upstream_response.is_error:
            return _error_response(
                status_code=502,
                code="GENERATION_FAILED",
                message=(
                    "Generation backend returned "
                    f"HTTP {upstream_response.status_code}"
                ),
                request_id=request_id,
                retryable=upstream_response.status_code >= 500,
            )

        try:
            generation = upstream_response.json()
            answer = generation["choices"][0]["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("empty answer")
        except (KeyError, IndexError, TypeError, ValueError):
            return _error_response(
                status_code=502,
                code="INVALID_GENERATION_RESPONSE",
                message="Generation backend returned an invalid response",
                request_id=request_id,
                retryable=True,
            )

        usage = generation.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        prompt_tokens = _nonnegative_int(usage.get("prompt_tokens"))
        completion_tokens = _nonnegative_int(usage.get("completion_tokens"))
        total_tokens = _nonnegative_int(usage.get("total_tokens"))
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        token_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
        observation.input_tokens = prompt_tokens
        observation.output_tokens = completion_tokens
        observation.citation_count = len(evidence)
        total_ms = (perf_counter() - started) * 1000
        return JSONResponse(
            {
                "request_id": request_id,
                "answer": answer,
                "citations": build_citations(evidence),
                "route": rag_route.name,
                "usage": token_usage,
                "latency_ms": {
                    "retrieval": round(retrieval_ms, 2),
                    "rerank": round(rerank_ms, 2),
                    "generation": round(generation_ms, 2),
                    "total": round(total_ms, 2),
                },
            }
        )

    @application.post("/v1/report/generate")
    async def generate_report(request: Request) -> Response:
        request_id = _request_id(request)
        observation = _observation(request)
        observation.route = report_route.name
        started = perf_counter()
        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be valid JSON",
                request_id=request_id,
                retryable=False,
            )

        try:
            report_request = ReportGenerateRequest.model_validate(payload)
        except ValidationError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body does not match the report schema",
                request_id=request_id,
                retryable=False,
            )

        query = build_report_query(report_request)
        retrieval_started = perf_counter()
        try:
            candidates = await run_in_threadpool(
                resolved_knowledge_base.search,
                query,
                limit=resolved_settings.report_retrieve_limit,
                document_ids=frozenset(report_request.document_ids),
            )
        except (OSError, RuntimeError, ValueError):
            return _error_response(
                status_code=503,
                code="KNOWLEDGE_BASE_UNAVAILABLE",
                message="Knowledge base is unavailable",
                request_id=request_id,
                retryable=True,
            )
        retrieval_ms = (perf_counter() - retrieval_started) * 1000
        observation.retrieval_ms = retrieval_ms
        observation.retrieved_chunks = len(candidates)

        rerank_started = perf_counter()
        try:
            evidence = await run_in_threadpool(
                rerank_search_results,
                query,
                candidates,
                resolved_reranker_backend,
                limit=resolved_settings.report_top_n,
            )
        except (RerankerBackendError, ValueError):
            return _error_response(
                status_code=503,
                code="RERANKER_UNAVAILABLE",
                message="Reranker backend is unavailable",
                request_id=request_id,
                retryable=True,
            )
        rerank_ms = (perf_counter() - rerank_started) * 1000
        observation.rerank_ms = rerank_ms
        observation.selected_chunks = len(evidence)

        if not evidence:
            observation.empty_retrieval = True
            return _error_response(
                status_code=422,
                code="INSUFFICIENT_EVIDENCE",
                message="No evidence matched the requested document scope",
                request_id=request_id,
                retryable=False,
            )

        client: httpx.AsyncClient = request.app.state.upstream_client
        generation_started = perf_counter()
        token_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        report = None
        format_retry_count = 0
        for attempt in range(2):
            generation_payload = report_route.apply(
                {
                    "model": report_route.name,
                    "messages": build_report_messages(
                        report_request,
                        evidence,
                        retry=attempt == 1,
                    ),
                    "temperature": 0.0,
                    "max_tokens": resolved_settings.report_max_tokens,
                    "stream": False,
                    "response_format": {"type": "json_object"},
                }
            )
            try:
                upstream_response = await client.post(
                    "/v1/chat/completions",
                    json=generation_payload,
                    headers={"x-request-id": request_id},
                    timeout=httpx.Timeout(
                        report_route.timeout_seconds,
                        connect=resolved_settings.connect_timeout_seconds,
                    ),
                )
            except httpx.TimeoutException:
                return _error_response(
                    status_code=504,
                    code="MODEL_TIMEOUT",
                    message="Report generation timed out",
                    request_id=request_id,
                    retryable=True,
                )
            except httpx.RequestError:
                return _error_response(
                    status_code=503,
                    code="MODEL_UNAVAILABLE",
                    message="Generation backend is unavailable",
                    request_id=request_id,
                    retryable=True,
                )

            if upstream_response.is_error:
                return _error_response(
                    status_code=502,
                    code="GENERATION_FAILED",
                    message=(
                        "Generation backend returned "
                        f"HTTP {upstream_response.status_code}"
                    ),
                    request_id=request_id,
                    retryable=upstream_response.status_code >= 500,
                )

            try:
                generation = upstream_response.json()
            except ValueError:
                generation = {}
            if not isinstance(generation, dict):
                generation = {}

            usage = generation.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = _nonnegative_int(usage.get("prompt_tokens"))
                completion_tokens = _nonnegative_int(
                    usage.get("completion_tokens")
                )
                total_tokens = _nonnegative_int(usage.get("total_tokens"))
                if total_tokens == 0:
                    total_tokens = prompt_tokens + completion_tokens
                token_usage["prompt_tokens"] += prompt_tokens
                token_usage["completion_tokens"] += completion_tokens
                token_usage["total_tokens"] += total_tokens

            try:
                content = generation["choices"][0]["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty report")
                report = validate_report(
                    content,
                    evidence,
                    expected_title=report_request.template.title,
                )
            except (KeyError, IndexError, TypeError, ValidationError, ValueError):
                observation.output_validation_failures += 1
                if attempt == 0:
                    format_retry_count = 1
                    observation.retries = 1
                    request.app.state.report_format_retry_total += 1
                    continue
                return _error_response(
                    status_code=502,
                    code="FORMAT_ERROR",
                    message="Report output failed schema validation after one retry",
                    request_id=request_id,
                    retryable=False,
                )
            break

        if report is None:
            return _error_response(
                status_code=502,
                code="FORMAT_ERROR",
                message="Report output could not be validated",
                request_id=request_id,
                retryable=False,
            )

        generation_ms = (perf_counter() - generation_started) * 1000
        observation.generation_ms = generation_ms
        observation.input_tokens = token_usage["prompt_tokens"]
        observation.output_tokens = token_usage["completion_tokens"]
        observation.citation_count = len(report.citations)
        total_ms = (perf_counter() - started) * 1000
        return JSONResponse(
            {
                "request_id": request_id,
                **report.model_dump(),
                "route": report_route.name,
                "format_retry_count": format_retry_count,
                "usage": token_usage,
                "latency_ms": {
                    "retrieval": round(retrieval_ms, 2),
                    "rerank": round(rerank_ms, 2),
                    "generation": round(generation_ms, 2),
                    "total": round(total_ms, 2),
                },
                "evidence": build_citations(evidence),
            }
        )

    @application.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        request_id = _request_id(request)
        observation = _observation(request)
        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be valid JSON",
                request_id=request_id,
                retryable=False,
            )

        if not isinstance(payload, dict):
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request body must be a JSON object",
                request_id=request_id,
                retryable=False,
            )

        requested_model = payload.get("model")
        if not isinstance(requested_model, str) or not requested_model:
            return _error_response(
                status_code=400,
                code="INVALID_REQUEST",
                message="Request field 'model' must be a non-empty string",
                request_id=request_id,
                retryable=False,
            )

        route = resolved_registry.get(requested_model)
        if route is None:
            return _error_response(
                status_code=404,
                code="MODEL_NOT_FOUND",
                message=f"The model {requested_model!r} does not exist",
                request_id=request_id,
                retryable=False,
            )
        observation.route = route.name

        upstream_payload = route.apply(payload)

        client: httpx.AsyncClient = request.app.state.upstream_client
        upstream_request = client.build_request(
            "POST",
            "/v1/chat/completions",
            json=upstream_payload,
            headers={"x-request-id": request_id},
            timeout=httpx.Timeout(
                route.timeout_seconds,
                connect=resolved_settings.connect_timeout_seconds,
            ),
        )

        generation_started = perf_counter()
        try:
            upstream_response = await client.send(
                upstream_request,
                stream=bool(upstream_payload.get("stream")),
            )
        except httpx.TimeoutException:
            return _error_response(
                status_code=504,
                code="MODEL_TIMEOUT",
                message="Generation request timed out",
                request_id=request_id,
                retryable=True,
            )
        except httpx.RequestError:
            return _error_response(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message="Generation backend is unavailable",
                request_id=request_id,
                retryable=True,
            )
        observation.generation_ms = (
            perf_counter() - generation_started
        ) * 1000

        headers = _response_headers(upstream_response, route)
        if upstream_response.is_error:
            observation.failure_type = "UPSTREAM_ERROR"
        if not upstream_payload.get("stream"):
            try:
                upstream_json = json.loads(upstream_response.content)
                usage = upstream_json.get("usage", {})
                if isinstance(usage, dict):
                    observation.input_tokens = _nonnegative_int(
                        usage.get("prompt_tokens")
                    )
                    observation.output_tokens = _nonnegative_int(
                        usage.get("completion_tokens")
                    )
            except (AttributeError, TypeError, ValueError):
                pass
            return Response(
                content=upstream_response.content,
                status_code=upstream_response.status_code,
                headers=headers,
            )

        if upstream_response.is_error:
            body = await upstream_response.aread()
            await upstream_response.aclose()
            return Response(
                content=body,
                status_code=upstream_response.status_code,
                headers=headers,
            )

        async def stream_body() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream_response.aiter_raw():
                    yield chunk
            finally:
                await upstream_response.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=upstream_response.status_code,
            headers=headers,
        )

    return application


app = create_app()
