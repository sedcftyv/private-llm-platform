#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Validate structured report generation against the live RAG stack."""

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

from private_llm_platform.knowledge.reporting import StructuredReport


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    args = parser.parse_args()

    payload = {
        "topic": "差旅住宿报销流程与合规风险",
        "template": {
            "title": "差旅住宿制度分析",
            "instructions": "总结报销材料、超标审批流程、违规风险和改进建议。",
        },
        "document_ids": ["travel-policy"],
    }
    try:
        result = _post(f"{args.base_url}/v1/report/generate", payload)
        report = StructuredReport.model_validate(
            {field: result[field] for field in StructuredReport.model_fields}
        )
        evidence_ids = {item["chunk_id"] for item in result["evidence"]}
        if result["route"] != "qwen3-reasoning":
            raise RuntimeError("report used an unexpected route")
        if report.title != payload["template"]["title"]:
            raise RuntimeError("report title did not match the template")
        if not set(report.citations).issubset(evidence_ids):
            raise RuntimeError("report cited evidence outside the supplied context")
        if result["format_retry_count"] not in {0, 1}:
            raise RuntimeError("report retry count was invalid")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(
            f"Day 7 report smoke test failed: HTTP {exc.code}: {body}",
            file=sys.stderr,
        )
        return 1
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Day 7 report smoke test failed: {exc}", file=sys.stderr)
        return 1

    print("Day 7 report smoke test passed")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
