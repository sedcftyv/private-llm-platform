#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Run the versioned quality gate and deterministic failure attribution."""

import argparse
import json
from pathlib import Path
from typing import Any

from private_llm_platform.evaluation.generation import GenerationRecord
from private_llm_platform.evaluation.regression import (
    attribute_failures,
    load_regression_checks,
    run_regression_checks,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrieval-report",
        type=Path,
        default=Path("artifacts/day9/retrieval-evaluation.json"),
    )
    parser.add_argument(
        "--generation-report",
        type=Path,
        default=Path("artifacts/day10/generation-evaluation.json"),
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=Path("artifacts/day10/generation-responses.jsonl"),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("evals/regression_thresholds.toml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/day11/regression-report.json"),
    )
    args = parser.parse_args()

    retrieval_report = _read_json(args.retrieval_report)
    generation_report = _read_json(args.generation_report)
    records = _read_records(args.responses)
    gate = run_regression_checks(
        retrieval_report,
        generation_report,
        load_regression_checks(args.policy),
    )
    attribution = attribute_failures(
        retrieval_report,
        generation_report,
        records,
    )
    report = {
        "retrieval_report": str(args.retrieval_report),
        "generation_report": str(args.generation_report),
        "responses": str(args.responses),
        "policy": str(args.policy),
        "gate": gate,
        "failure_attribution": attribution,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "status": gate["status"],
        "passed_checks": gate["passed_count"],
        "failed_checks": gate["failed_count"],
        "passed_samples": attribution["passed_sample_count"],
        "failed_samples": attribution["failed_sample_count"],
        "failure_counts": attribution["failure_counts"],
        "output": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if gate["status"] == "PASS" else 1


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report must contain a JSON object: {path}")
    return value


def _read_records(path: Path) -> list[GenerationRecord]:
    return [
        GenerationRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    raise SystemExit(main())
