#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Validate the live reranker endpoint with real policy passages."""

import argparse
import json
import urllib.error
import urllib.request
from typing import Any


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="bge-reranker-base")
    args = parser.parse_args()

    documents = [
        {
            "id": "lodging-standard",
            "text": "住宿费用在城市标准以内的，凭发票和住宿清单据实报销。",
        },
        {
            "id": "lodging-exception",
            "text": (
                "住宿费超过标准时，应提交书面说明和酒店价格证明，"
                "并由部门负责人和财务负责人审批。"
            ),
        },
        {
            "id": "account-security",
            "text": "发现账号异常登录时，应立即修改密码并报告。",
        },
    ]

    try:
        response = _post(
            f"{args.base_url}/v1/rerank",
            {
                "model": args.model,
                "query": "住宿费超标后需要什么材料和审批？",
                "documents": documents,
                "top_n": 3,
                "return_documents": True,
            },
        )
        results = response["results"]
        if response["model"] != args.model or len(results) != 3:
            raise RuntimeError("unexpected reranker response")
        if results[0]["document"]["id"] != "lodging-exception":
            raise RuntimeError("the relevant exception policy was not ranked first")
        if any(not 0.0 <= item["relevance_score"] <= 1.0 for item in results):
            raise RuntimeError("reranker scores were not normalized")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        print(f"Day 5 reranker smoke test failed: HTTP {exc.code}: {body}")
        return 1
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Day 5 reranker smoke test failed: {exc}")
        return 1

    print("Day 5 reranker smoke test passed")
    print(f"model: {args.model}")
    print("top result: lodging-exception")
    print(f"top score: {results[0]['relevance_score']:.6f}")
    print("normalized scores: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
