"""Tests for the HTTP gateway and logical model routes."""

import base64
import json
import logging
from collections.abc import AsyncIterator, Sequence

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from private_llm_platform.gateway.app import create_app
from private_llm_platform.gateway.config import GatewaySettings
from private_llm_platform.knowledge.embedding import EmbeddingResult
from private_llm_platform.knowledge.models import DocumentChunk, SearchResult
from private_llm_platform.knowledge.store import KnowledgeBase


class MockAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class FakeEmbeddingBackend:
    model_name = "bge-small-zh-v1.5"

    def encode_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        vectors = np.asarray(
            [[float(index + 1), 0.5, -0.5] for index, _ in enumerate(texts)],
            dtype=np.float32,
        )
        return EmbeddingResult(vectors=vectors, prompt_tokens=7 * len(texts))

    def encode_queries(self, texts: Sequence[str]) -> EmbeddingResult:
        return self.encode_documents(texts)


class FakeRerankerBackend:
    model_name = "bge-reranker-base"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        assert query
        return [
            0.95 if "超标" in document else 0.2 if "住宿" in document else 0.01
            for document in documents
        ]


class FakeKnowledgeBase:
    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = results if results is not None else _search_results()
        self.last_document_ids: frozenset[str] | None = None

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        document_ids: frozenset[str] | None = None,
    ) -> list[SearchResult]:
        assert query
        self.last_document_ids = document_ids
        results = self.results
        if document_ids is not None:
            results = [
                result
                for result in results
                if result.chunk.document_id in document_ids
            ]
        return results[:limit]


def _search_results() -> list[SearchResult]:
    chunks = [
        DocumentChunk(
            chunk_id="travel-normal",
            document_id="travel-policy",
            document_title="差旅报销制度",
            section="住宿标准",
            content="住宿标准以内凭发票和住宿清单报销。",
            source_path="documents/travel_policy.md",
            version="2026-11",
        ),
        DocumentChunk(
            chunk_id="travel-exception",
            document_id="travel-policy",
            document_title="差旅报销制度",
            section="住宿费超标处理",
            content="住宿费超标需要书面说明、价格证明和两级审批。",
            source_path="documents/travel_policy.md",
            version="2026-11",
        ),
    ]
    return [
        SearchResult(chunk=chunks[0], score=0.82, rank=1),
        SearchResult(chunk=chunks[1], score=0.78, rank=2),
    ]


def make_client(
    handler: httpx.MockTransport,
    *,
    embedding_backend: FakeEmbeddingBackend | None = None,
    reranker_backend: FakeRerankerBackend | None = None,
    knowledge_base: KnowledgeBase | None = None,
    request_logger: logging.Logger | None = None,
) -> TestClient:
    app = create_app(
        GatewaySettings(upstream_base_url="http://upstream.test"),
        upstream_transport=handler,
        embedding_backend=embedding_backend,
        reranker_backend=reranker_backend,
        knowledge_base=knowledge_base,
        request_logger=request_logger,
    )
    return TestClient(app)


def test_health_does_not_require_upstream() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(transport) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-request-id"]


def test_ready_checks_upstream_health() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200)

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_ready_reports_unavailable_upstream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.get("/ready", headers={"x-request-id": "test-request"})

    assert response.status_code == 503
    assert response.json()["error"] == {
        "code": "MODEL_UNAVAILABLE",
        "message": "Generation backend is unavailable",
        "request_id": "test-request",
        "retryable": True,
    }


def test_models_lists_registered_generation_and_embedding_models() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(transport) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [
        "bge-reranker-base",
        "bge-small-zh-v1.5",
        "qwen3-fast",
        "qwen3-reasoning",
    ]
    assert all(isinstance(model["created"], int) for model in response.json()["data"])


def test_embeddings_returns_openai_compatible_float_vectors() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(
        transport,
        embedding_backend=FakeEmbeddingBackend(),
    ) as client:
        response = client.post(
            "/v1/embeddings",
            json={
                "model": "bge-small-zh-v1.5",
                "input": ["住宿费如何报销", "账号异常怎么办"],
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "object": "list",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.5, -0.5]},
            {"object": "embedding", "index": 1, "embedding": [2.0, 0.5, -0.5]},
        ],
        "model": "bge-small-zh-v1.5",
        "usage": {"prompt_tokens": 14, "total_tokens": 14},
    }


def test_embeddings_supports_base64_encoding() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(
        transport,
        embedding_backend=FakeEmbeddingBackend(),
    ) as client:
        response = client.post(
            "/v1/embeddings",
            json={
                "model": "bge-small-zh-v1.5",
                "input": "住宿费如何报销",
                "encoding_format": "base64",
            },
        )

    encoded = response.json()["data"][0]["embedding"]
    vector = np.frombuffer(base64.b64decode(encoded), dtype="<f4")
    assert response.status_code == 200
    assert vector.tolist() == [1.0, 0.5, -0.5]


def test_embeddings_rejects_token_ids_and_unknown_model() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(
        transport,
        embedding_backend=FakeEmbeddingBackend(),
    ) as client:
        token_response = client.post(
            "/v1/embeddings",
            json={"model": "bge-small-zh-v1.5", "input": [1, 2, 3]},
        )
        model_response = client.post(
            "/v1/embeddings",
            json={"model": "unknown", "input": "hello"},
        )
        missing_model_response = client.post(
            "/v1/embeddings",
            json={"input": "hello"},
        )
        dimensions_response = client.post(
            "/v1/embeddings",
            json={
                "model": "bge-small-zh-v1.5",
                "input": "hello",
                "dimensions": 2,
            },
        )

    assert token_response.status_code == 400
    assert token_response.json()["error"]["code"] == "INVALID_REQUEST"
    assert model_response.status_code == 404
    assert model_response.json()["error"]["code"] == "MODEL_NOT_FOUND"
    assert missing_model_response.status_code == 400
    assert missing_model_response.json()["error"]["code"] == "INVALID_REQUEST"
    assert dimensions_response.status_code == 400
    assert dimensions_response.json()["error"]["code"] == "UNSUPPORTED_DIMENSIONS"


def test_rerank_orders_documents_and_optionally_returns_them() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    documents = [
        {"id": "normal", "text": "住宿标准以内凭发票报销。"},
        {"id": "exception", "text": "住宿费超标需要说明和审批。"},
        {"id": "security", "text": "账号异常后修改密码。"},
    ]
    with make_client(
        transport,
        reranker_backend=FakeRerankerBackend(),
    ) as client:
        response = client.post(
            "/v1/rerank",
            json={
                "model": "bge-reranker-base",
                "query": "住宿费超标怎么办？",
                "documents": documents,
                "top_n": 2,
                "return_documents": True,
            },
        )

    assert response.status_code == 200
    assert response.json()["model"] == "bge-reranker-base"
    assert response.json()["results"] == [
        {
            "index": 1,
            "relevance_score": 0.95,
            "document": documents[1],
        },
        {
            "index": 0,
            "relevance_score": 0.2,
            "document": documents[0],
        },
    ]


def test_rerank_rejects_invalid_requests_without_loading_model() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500))
    with make_client(
        transport,
        reranker_backend=FakeRerankerBackend(),
    ) as client:
        unknown_model = client.post(
            "/v1/rerank",
            json={"model": "unknown", "query": "q", "documents": ["d"]},
        )
        empty_query = client.post(
            "/v1/rerank",
            json={
                "model": "bge-reranker-base",
                "query": "",
                "documents": ["d"],
            },
        )
        invalid_documents = client.post(
            "/v1/rerank",
            json={
                "model": "bge-reranker-base",
                "query": "q",
                "documents": [{"id": "missing-text"}],
            },
        )

    assert unknown_model.status_code == 404
    assert unknown_model.json()["error"]["code"] == "MODEL_NOT_FOUND"
    assert empty_query.status_code == 400
    assert invalid_documents.status_code == 400


def test_knowledge_chat_returns_grounded_answer_and_traceable_citations() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3-4b"
        assert payload["temperature"] == 0.0
        assert payload["max_tokens"] == 512
        assert payload["stream"] is False
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert "只根据给定资料回答" in payload["messages"][0]["content"]
        assert "[1]" in payload["messages"][1]["content"]
        assert "住宿费超标处理" in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "需要提交说明和证明并完成审批。[1]",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 18,
                    "total_tokens": 138,
                },
            },
        )

    with make_client(
        httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase(),
    ) as client:
        response = client.post(
            "/v1/knowledge/chat",
            headers={"x-request-id": "rag-request"},
            json={"query": "住宿费超标后需要哪些材料和审批？"},
        )

    body = response.json()
    assert response.status_code == 200
    assert body["request_id"] == "rag-request"
    assert body["answer"] == "需要提交说明和证明并完成审批。[1]"
    assert body["route"] == "qwen3-fast"
    assert body["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 18,
        "total_tokens": 138,
    }
    assert body["citations"][0]["chunk_id"] == "travel-exception"
    assert body["citations"][0]["index"] == 1
    assert body["citations"][0]["retrieval_rank"] == 2
    assert body["citations"][0]["rank"] == 1
    assert body["citations"][0]["retrieval_score"] == 0.78
    assert body["citations"][0]["rerank_score"] == 0.95
    assert all(value >= 0 for value in body["latency_ms"].values())


def test_metrics_and_structured_logs_are_content_free(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "合规回答。[1]"}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 18,
                    "total_tokens": 138,
                },
            },
        )

    logger = logging.getLogger("test.gateway.requests")
    caplog.set_level(logging.INFO, logger=logger.name)
    with make_client(
        httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase(),
        request_logger=logger,
    ) as client:
        response = client.post(
            "/v1/knowledge/chat",
            headers={"x-request-id": "observable-request"},
            json={"query": "这是不能进入日志的敏感问题"},
        )
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert "llm_gateway_requests_total" in metrics
    assert 'endpoint="/v1/knowledge/chat"' in metrics
    assert 'route="qwen3-fast"' in metrics
    assert "llm_gateway_input_tokens_total" in metrics
    assert "rag_retrieval_duration_seconds" in metrics
    assert "rag_rerank_duration_seconds" in metrics
    assert "rag_citations_per_response" in metrics
    log_messages = [
        record.message
        for record in caplog.records
        if '"endpoint":"/v1/knowledge/chat"' in record.message
    ]
    assert len(log_messages) == 1
    log = json.loads(log_messages[0])
    assert log["request_id"] == "observable-request"
    assert log["route"] == "qwen3-fast"
    assert log["input_tokens"] == 120
    assert log["output_tokens"] == 18
    assert log["citation_count"] == 2
    assert "敏感问题" not in log_messages[0]
    assert "合规回答" not in log_messages[0]


def test_knowledge_chat_refuses_when_retrieval_returns_no_evidence() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("generation must not be called without evidence")

    with make_client(
        httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase([]),
    ) as client:
        response = client.post(
            "/v1/knowledge/chat",
            json={"query": "资料中没有的问题"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == "根据当前资料无法确定。"
    assert response.json()["citations"] == []
    assert response.json()["usage"]["total_tokens"] == 0


def test_knowledge_chat_rejects_invalid_query_model_and_streaming() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("upstream must not be called")

    with make_client(
        httpx.MockTransport(handler),
        knowledge_base=FakeKnowledgeBase(),
    ) as client:
        empty_query = client.post("/v1/knowledge/chat", json={"query": ""})
        wrong_model = client.post(
            "/v1/knowledge/chat",
            json={"query": "问题", "model": "qwen3-reasoning"},
        )
        streaming = client.post(
            "/v1/knowledge/chat",
            json={"query": "问题", "stream": True},
        )
        metrics = client.get("/metrics").text

    assert empty_query.status_code == 400
    assert wrong_model.status_code == 400
    assert streaming.status_code == 400
    assert (
        'llm_gateway_request_errors_total{endpoint="/v1/knowledge/chat",'
        'error_code="INVALID_REQUEST"} 3.0'
    ) in metrics


def _report_request() -> dict[str, object]:
    return {
        "topic": "差旅住宿报销流程与合规风险",
        "template": {
            "title": "差旅住宿制度分析",
            "instructions": "总结材料、审批流程和违规风险。",
        },
        "document_ids": ["travel-policy"],
    }


def _valid_report() -> dict[str, object]:
    return {
        "title": "差旅住宿制度分析",
        "summary": "住宿报销需要合规材料，超标情形需要额外审批。",
        "findings": ["标准内住宿凭发票和住宿清单报销。"],
        "risks": ["缺少说明或审批时，超标部分由个人承担。"],
        "recommendations": ["超标时同步保存价格或满房证明。"],
        "citations": ["travel-exception"],
    }


def test_report_generate_returns_validated_report_and_evidence() -> None:
    knowledge_base = FakeKnowledgeBase()

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["model"] == "qwen3-4b"
        assert payload["chat_template_kwargs"]["enable_thinking"] is True
        assert payload["response_format"] == {"type": "json_object"}
        assert "JSON" in payload["messages"][0]["content"]
        assert "travel-exception" in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(_valid_report()),
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 80,
                    "total_tokens": 280,
                },
            },
        )

    with make_client(
        httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=knowledge_base,
    ) as client:
        response = client.post(
            "/v1/report/generate",
            headers={"x-request-id": "report-request"},
            json=_report_request(),
        )

    body = response.json()
    assert response.status_code == 200
    assert body["request_id"] == "report-request"
    assert body["title"] == "差旅住宿制度分析"
    assert body["citations"] == ["travel-exception"]
    assert body["route"] == "qwen3-reasoning"
    assert body["format_retry_count"] == 0
    assert body["usage"]["total_tokens"] == 280
    assert body["evidence"][0]["chunk_id"] == "travel-exception"
    assert knowledge_base.last_document_ids == frozenset({"travel-policy"})


def test_report_generate_retries_once_after_schema_failure() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        payload = json.loads(request.content)
        if attempts == 1:
            content = json.dumps({"title": "missing fields"})
            assert "上一次输出未通过校验" not in payload["messages"][1]["content"]
        else:
            content = json.dumps(_valid_report())
            assert "上一次输出未通过校验" in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "total_tokens": 140,
                },
            },
        )

    app = create_app(
        GatewaySettings(upstream_base_url="http://upstream.test"),
        upstream_transport=httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/report/generate", json=_report_request())
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert attempts == 2
    assert response.json()["format_retry_count"] == 1
    assert response.json()["usage"]["total_tokens"] == 280
    assert app.state.report_format_retry_total == 1
    assert (
        'llm_gateway_retries_total{endpoint="/v1/report/generate",'
        'route="qwen3-reasoning"} 1.0'
    ) in metrics
    assert (
        'rag_output_validation_failures_total{endpoint="/v1/report/generate",'
        'route="qwen3-reasoning"} 1.0'
    ) in metrics


def test_report_generate_stops_after_one_failed_retry() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}]},
        )

    app = create_app(
        GatewaySettings(upstream_base_url="http://upstream.test"),
        upstream_transport=httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase(),
    )
    with TestClient(app) as client:
        response = client.post("/v1/report/generate", json=_report_request())

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "FORMAT_ERROR"
    assert response.json()["error"]["retryable"] is False
    assert attempts == 2
    assert app.state.report_format_retry_total == 1


def test_report_generate_validates_request_and_document_scope() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("upstream must not be called")

    with make_client(
        httpx.MockTransport(handler),
        reranker_backend=FakeRerankerBackend(),
        knowledge_base=FakeKnowledgeBase(),
    ) as client:
        invalid = client.post(
            "/v1/report/generate",
            json={**_report_request(), "document_ids": ["travel-policy"] * 2},
        )
        no_evidence = client.post(
            "/v1/report/generate",
            json={**_report_request(), "document_ids": ["security-policy"]},
        )

    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "INVALID_REQUEST"
    assert no_evidence.status_code == 422
    assert no_evidence.json()["error"]["code"] == "INSUFFICIENT_EVIDENCE"


def test_non_streaming_chat_completion_is_forwarded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["x-request-id"] == "request-123"
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3-4b"
        assert payload["chat_template_kwargs"] == {
            "custom_option": "preserved",
            "enable_thinking": False,
        }
        assert request.extensions["timeout"]["read"] == 60.0
        return httpx.Response(
            200,
            json={
                "id": "completion-1",
                "choices": [
                    {"message": {"role": "assistant", "content": "hello"}}
                ],
            },
        )

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"x-request-id": "request-123"},
            json={
                "model": "qwen3-fast",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {
                    "custom_option": "preserved",
                    "enable_thinking": True,
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"
    assert response.headers["x-request-id"] == "request-123"
    assert response.headers["x-upstream-status"] == "200"
    assert response.headers["x-model-route"] == "qwen3-fast"
    assert response.headers["x-model-backend"] == "qwen3"
    assert response.headers["x-upstream-model"] == "qwen3-4b"
    assert response.headers["x-thinking-enabled"] == "false"


def test_reasoning_route_enables_thinking() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3-4b"
        assert payload["chat_template_kwargs"]["enable_thinking"] is True
        assert request.extensions["timeout"]["read"] == 120.0
        return httpx.Response(200, json={"choices": []})

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-reasoning",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    assert response.status_code == 200
    assert response.headers["x-model-route"] == "qwen3-reasoning"
    assert response.headers["x-thinking-enabled"] == "true"


def test_unknown_model_is_rejected_without_calling_upstream() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("upstream must not be called")

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "unknown-model",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_NOT_FOUND"
    assert response.json()["error"]["retryable"] is False


def test_missing_model_is_rejected_without_calling_upstream() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("upstream must not be called")

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_chat_completion_reports_unavailable_upstream() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen3-fast",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    assert response.json()["error"]["retryable"] is True


def test_streaming_chat_completion_preserves_sse_body() -> None:
    sse_body = (
        b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["model"] == "qwen3-4b"
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        return httpx.Response(
            200,
            stream=MockAsyncByteStream(
                [sse_body[:25], sse_body[25:70], sse_body[70:]]
            ),
            headers={"content-type": "text/event-stream"},
        )

    with make_client(httpx.MockTransport(handler)) as client, client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "qwen3-fast",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    ) as response:
        body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-model-route"] == "qwen3-fast"
    assert body == sse_body


def test_invalid_json_is_rejected_without_calling_upstream() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("upstream must not be called")

    with make_client(httpx.MockTransport(handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            content=b"not-json",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
