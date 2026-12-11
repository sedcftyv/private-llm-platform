"""Audit final project evidence and resume claims without loading models."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/day15/final-audit.json"),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def check_equal(name: str, actual: object, expected: object) -> AuditCheck:
    detail = f"actual={actual!r}, expected={expected!r}"
    return AuditCheck(name, actual == expected, detail)


def check_close(
    name: str,
    actual: float,
    expected: float,
    *,
    tolerance: float = 1e-6,
) -> AuditCheck:
    passed = abs(actual - expected) <= tolerance
    return AuditCheck(name, passed, f"actual={actual}, expected={expected}")


def run_audit() -> list[AuditCheck]:
    checks: list[AuditCheck] = []

    day_readmes = [Path(f"artifacts/day{day}/README.md") for day in range(1, 15)]
    missing_readmes = [str(path) for path in day_readmes if not path.is_file()]
    checks.append(
        AuditCheck(
            "day_1_to_14_evidence",
            not missing_readmes,
            (
                "all README evidence exists"
                if not missing_readmes
                else str(missing_readmes)
            ),
        )
    )

    dataset_path = Path("evals/datasets/knowledge_eval.jsonl")
    dataset = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checks.extend(
        [
            check_equal("evaluation_sample_count", len(dataset), 40),
            check_equal(
                "evaluation_split",
                {
                    "dev": sum(item["split"] == "dev" for item in dataset),
                    "test": sum(item["split"] == "test" for item in dataset),
                },
                {"dev": 30, "test": 10},
            ),
            check_equal(
                "abstention_sample_count",
                sum(bool(item["should_abstain"]) for item in dataset),
                5,
            ),
        ]
    )

    retrieval = read_json(Path("artifacts/day9/retrieval-evaluation.json"))
    overall = retrieval["overall"]
    checks.extend(
        [
            check_close(
                "retrieval_recall_at_5",
                overall["retrieval"]["recall_at"]["5"],
                0.928571,
            ),
            check_close(
                "rerank_recall_at_5",
                overall["rerank"]["recall_at"]["5"],
                0.992857,
            ),
            check_close("retrieval_mrr", overall["retrieval"]["mrr"], 0.9),
            check_close("rerank_mrr", overall["rerank"]["mrr"], 1.0),
        ]
    )

    generation = read_json(Path("artifacts/day10/generation-evaluation.json"))
    metrics = generation["metrics"]
    checks.extend(
        [
            check_close(
                "required_fact_coverage",
                metrics["required_fact_coverage_micro"],
                0.864865,
            ),
            check_close(
                "citation_validity",
                metrics["citation_validity_rate"],
                1.0,
            ),
            check_close(
                "abstention_accuracy",
                metrics["abstention_accuracy"],
                1.0,
            ),
            check_close(
                "request_success_rate",
                metrics["request_success_rate"],
                1.0,
            ),
        ]
    )

    regression = read_json(Path("artifacts/day11/regression-report.json"))
    checks.extend(
        [
            check_equal("regression_gate", regression["gate"]["status"], "PASS"),
            check_equal(
                "regression_check_count",
                regression["gate"]["check_count"],
                10,
            ),
            check_equal(
                "failure_attribution",
                regression["failure_attribution"]["failure_counts"],
                {"CITATION_ERROR": 1, "GENERATION_OMISSION": 12},
            ),
        ]
    )

    raw_results = [
        read_json(path) for path in sorted(Path("artifacts/day13/raw").glob("*.json"))
    ]
    capacity = read_json(Path("artifacts/day13/summary.json"))
    concurrency_32 = next(
        row
        for row in capacity["rows"]
        if row["workload"] == "rag"
        and row["optimization_level"] == 0
        and row["concurrency"] == 32
    )
    checks.extend(
        [
            check_equal("benchmark_result_count", len(raw_results), 24),
            check_equal(
                "benchmark_completed_requests",
                sum(result["completed"] for result in raw_results),
                2400,
            ),
            check_equal(
                "benchmark_failed_requests",
                sum(result["failed"] for result in raw_results),
                0,
            ),
            check_equal(
                "recommended_max_tested_concurrency",
                capacity["recommended_max_concurrency"],
                32,
            ),
            check_close(
                "concurrency_32_request_throughput",
                concurrency_32["request_throughput"],
                3.652,
            ),
            check_close(
                "concurrency_32_p95_ttft",
                concurrency_32["p95_ttft_ms"],
                774.54,
            ),
            check_close(
                "concurrency_32_p95_tpot",
                concurrency_32["p95_tpot_ms"],
                61.704,
            ),
            check_close(
                "o0_to_o2_throughput_change",
                capacity["optimization_comparison_o0_to_o2"][
                    "request_throughput_change_percent"
                ],
                -15.15,
            ),
            check_close(
                "prefix_cache_throughput_change",
                capacity["prefix_cache_comparison_disabled_to_enabled"][
                    "request_throughput_change_percent"
                ],
                46.81,
            ),
        ]
    )

    demo = read_json(Path("artifacts/day14/demo-output.json"))
    demo_regression = demo["steps"][-1]
    checks.extend(
        [
            check_equal("day14_demo", demo["status"], "PASS"),
            check_equal("day14_demo_step_count", demo["step_count"], 7),
            check_equal(
                "simulated_regression_detection",
                demo_regression["simulated_regression_gate"],
                "FAIL",
            ),
        ]
    )

    claims = "\n".join(
        [
            Path("README.md").read_text(encoding="utf-8"),
            Path("report.md").read_text(encoding="utf-8"),
        ]
    )
    required_claims = (
        "0.992857",
        "0.864865",
        "3.652",
        "774.540",
        "61.704",
        "46.81%",
    )
    missing_claims = [claim for claim in required_claims if claim not in claims]
    checks.append(
        AuditCheck(
            "documented_claim_traceability",
            not missing_claims,
            "all key claims found" if not missing_claims else str(missing_claims),
        )
    )
    return checks


def main() -> int:
    args = parse_args()
    checks = run_audit()
    passed_count = sum(check.passed for check in checks)
    report = {
        "status": "PASS" if passed_count == len(checks) else "FAIL",
        "check_count": len(checks),
        "passed_count": passed_count,
        "failed_count": len(checks) - passed_count,
        "checks": [asdict(check) for check in checks],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
