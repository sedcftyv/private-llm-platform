#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Validate the live retrieval, reranking, and grounded generation pipeline."""

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument(
        "--query",
        default="住宿费超标需要提交哪些材料，并经过谁审批？",
    )
    args = parser.parse_args()

    try:
        result = _post(
            f"{args.base_url}/v1/knowledge/chat",
            {"query": args.query},
        )
        answer = result["answer"]
        citations = result["citations"]
        if result["route"] != "qwen3-fast":
            raise RuntimeError("knowledge chat used an unexpected route")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("knowledge answer was empty")
        if not citations:
            raise RuntimeError("knowledge answer returned no citations")
        if citations[0]["section"] != "住宿费超标处理":
            raise RuntimeError("the most relevant policy was not citation 1")
        if "[1]" not in answer:
            raise RuntimeError("knowledge answer did not cite the top evidence")
        if any(
            field not in citations[0]
            for field in (
                "retrieval_score",
                "rerank_score",
                "retrieval_rank",
                "rank",
            )
        ):
            raise RuntimeError("citation is missing retrieval trace metadata")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(
            f"Day 6 RAG smoke test failed: HTTP {exc.code}: {body}",
            file=sys.stderr,
        )
        return 1
    except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Day 6 RAG smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("Day 6 RAG smoke test passed")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
