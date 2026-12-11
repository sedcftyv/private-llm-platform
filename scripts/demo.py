#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Run the portfolio demonstration against a live private LLM gateway."""

import argparse
import json
import time
import urllib.error
import urllib.request
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from private_llm_platform.evaluation.regression import (
    load_regression_checks,
    run_regression_checks,
)

URL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/day14/demo-output.json"),
    )
    parser.add_argument("--include-report", action="store_true")
    return parser.parse_args()


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 300,
) -> tuple[dict[str, Any], dict[str, str], float]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method=method,
    )
    started = time.perf_counter()
    with URL_OPENER.open(request, timeout=timeout) as response:
        body = json.loads(response.read())
        headers = {key.lower(): value for key, value in response.headers.items()}
    return body, headers, round((time.perf_counter() - started) * 1000, 2)


def request_text(url: str, *, timeout: float = 30) -> tuple[str, float]:
    started = time.perf_counter()
    with URL_OPENER.open(url, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return body, round((time.perf_counter() - started) * 1000, 2)


def run_demo(base_url: str, include_report: bool) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []

    ready, _, latency = request_json("GET", f"{base_url}/ready")
    require(ready == {"status": "ready"}, "gateway is not ready")
    models, _, models_latency = request_json("GET", f"{base_url}/v1/models")
    model_ids = sorted(item["id"] for item in models["data"])
    required_models = {
        "qwen3-fast",
        "qwen3-reasoning",
        "bge-small-zh-v1.5",
        "bge-reranker-base",
    }
    require(required_models.issubset(model_ids), "model registry is incomplete")
    steps.append(
        {
            "name": "readiness_and_registry",
            "status": "PASS",
            "latency_ms": round(latency + models_latency, 2),
            "models": model_ids,
        }
    )
    print("[1/7] readiness and model registry: PASS", flush=True)

    fast, fast_headers, latency = request_json(
        "POST",
        f"{base_url}/v1/chat/completions",
        {
            "model": "qwen3-fast",
            "messages": [
                {"role": "user", "content": "用一句话说明企业模型网关的作用。"}
            ],
            "temperature": 0,
            "max_tokens": 64,
        },
    )
    fast_answer = fast["choices"][0]["message"]["content"].strip()
    require(bool(fast_answer), "fast route returned an empty answer")
    require(fast_headers.get("x-model-route") == "qwen3-fast", "wrong fast route")
    require(fast_headers.get("x-thinking-enabled") == "false", "thinking not disabled")
    steps.append(
        {
            "name": "fast_route",
            "status": "PASS",
            "latency_ms": latency,
            "route": fast_headers["x-model-route"],
            "thinking_enabled": fast_headers["x-thinking-enabled"],
            "answer": fast_answer,
        }
    )
    print("[2/7] fast model route: PASS", flush=True)

    reasoning, reasoning_headers, latency = request_json(
        "POST",
        f"{base_url}/v1/chat/completions",
        {
            "model": "qwen3-reasoning",
            "messages": [
                {"role": "user", "content": "17乘以19等于多少？请只回答数字。"}
            ],
            "temperature": 0,
            "max_tokens": 1024,
        },
    )
    reasoning_message = reasoning["choices"][0]["message"]
    reasoning_answer = (
        reasoning_message.get("content")
        or reasoning_message.get("reasoning_content")
        or ""
    ).strip()
    require(reasoning_answer.endswith("323"), "reasoning route returned a wrong answer")
    require(
        reasoning_headers.get("x-model-route") == "qwen3-reasoning",
        "wrong reasoning route",
    )
    require(
        reasoning_headers.get("x-thinking-enabled") == "true",
        "thinking not enabled",
    )
    steps.append(
        {
            "name": "reasoning_route",
            "status": "PASS",
            "latency_ms": latency,
            "route": reasoning_headers["x-model-route"],
            "thinking_enabled": reasoning_headers["x-thinking-enabled"],
            "answer": "323",
        }
    )
    print("[3/7] reasoning model route: PASS", flush=True)

    rag, _, latency = request_json(
        "POST",
        f"{base_url}/v1/knowledge/chat",
        {"query": "住宿费超标需要提交哪些材料，并经过谁审批？"},
    )
    require(rag["route"] == "qwen3-fast", "RAG used the wrong route")
    require(bool(rag["citations"]), "RAG returned no citations")
    require("[1]" in rag["answer"], "RAG answer did not cite evidence 1")
    citations = [
        {
            key: citation[key]
            for key in (
                "index",
                "document_id",
                "chunk_id",
                "section",
                "retrieval_rank",
                "rank",
            )
        }
        for citation in rag["citations"]
    ]
    steps.append(
        {
            "name": "grounded_rag",
            "status": "PASS",
            "latency_ms": latency,
            "answer": rag["answer"],
            "citations": citations,
            "citation_count": len(citations),
        }
    )
    print("[4/7] grounded RAG with citations: PASS", flush=True)

    abstention, _, latency = request_json(
        "POST",
        f"{base_url}/v1/knowledge/chat",
        {"query": "公司每天允许报销的工作餐金额上限是多少？"},
    )
    abstention_markers = (
        "根据当前资料无法确定",
        "无法确定",
        "资料不足",
        "信息不足",
    )
    abstained = any(marker in abstention["answer"] for marker in abstention_markers)
    require(abstained, "unanswerable question did not trigger abstention")
    steps.append(
        {
            "name": "unanswerable_abstention",
            "status": "PASS",
            "latency_ms": latency,
            "abstained": abstained,
            "answer": abstention["answer"],
        }
    )
    print("[5/7] unanswerable question abstention: PASS", flush=True)

    if include_report:
        report, _, latency = request_json(
            "POST",
            f"{base_url}/v1/report/generate",
            {
                "topic": "差旅住宿报销流程与合规风险",
                "template": {
                    "title": "差旅住宿制度分析",
                    "instructions": "总结材料、审批、风险和建议。",
                },
                "document_ids": ["travel-policy"],
            },
        )
        require(report["title"] == "差旅住宿制度分析", "wrong report title")
        steps.append(
            {
                "name": "structured_report",
                "status": "PASS",
                "latency_ms": latency,
                "title": report["title"],
                "citation_count": len(report["citations"]),
                "format_retry_count": report["format_retry_count"],
            }
        )

    metrics, latency = request_text(f"{base_url}/metrics")
    metric_names = (
        "llm_gateway_requests_total",
        "llm_gateway_request_duration_seconds",
        "llm_gateway_route_total",
        "rag_retrieval_duration_seconds",
        "rag_rerank_duration_seconds",
    )
    require(all(name in metrics for name in metric_names), "metrics are incomplete")
    steps.append(
        {
            "name": "prometheus_metrics",
            "status": "PASS",
            "latency_ms": latency,
            "verified_metrics": list(metric_names),
        }
    )
    print("[6/7] Prometheus metrics: PASS", flush=True)

    regression = read_json(Path("artifacts/day11/regression-report.json"))
    capacity = read_json(Path("artifacts/day13/summary.json"))
    require(regression["gate"]["status"] == "PASS", "regression gate is not passing")
    require(
        capacity["recommended_max_concurrency"] == 32,
        "capacity recommendation changed",
    )
    retrieval = read_json(Path("artifacts/day9/retrieval-evaluation.json"))
    generation = read_json(Path("artifacts/day10/generation-evaluation.json"))
    degraded_retrieval = deepcopy(retrieval)
    degraded_retrieval["overall"]["retrieval"]["recall_at"]["5"] = 0.5
    simulated_gate = run_regression_checks(
        degraded_retrieval,
        generation,
        load_regression_checks(Path("evals/regression_thresholds.toml")),
    )
    require(
        simulated_gate["status"] == "FAIL",
        "simulated retrieval regression was not detected",
    )
    failed_checks = [
        check["name"] for check in simulated_gate["checks"] if not check["passed"]
    ]
    steps.append(
        {
            "name": "offline_quality_and_capacity",
            "status": "PASS",
            "regression_gate": regression["gate"]["status"],
            "regression_checks": regression["gate"]["check_count"],
            "simulated_retrieval_recall_at_5": 0.5,
            "simulated_regression_gate": simulated_gate["status"],
            "simulated_failed_checks": failed_checks,
            "recommended_max_tested_concurrency": capacity[
                "recommended_max_concurrency"
            ],
            "slo": capacity["slo"],
        }
    )
    print("[7/7] regression gate and capacity evidence: PASS", flush=True)

    return {
        "status": "PASS",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base_url": base_url,
        "step_count": len(steps),
        "steps": steps,
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    args = parse_args()
    try:
        result = run_demo(args.base_url.rstrip("/"), args.include_report)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"Demo failed: HTTP {exc.code}: {body}")
        return 1
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Demo failed: {exc}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Demo passed; evidence saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
