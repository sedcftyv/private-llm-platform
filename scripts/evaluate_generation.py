#!/home/aida/vllm/private-llm-platform/.venv/bin/python
"""Collect live generation responses and score them deterministically."""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from private_llm_platform.evaluation.dataset import (
    EvaluationSample,
    load_evaluation_dataset,
)
from private_llm_platform.evaluation.generation import (
    GenerationRecord,
    build_generation_request,
    score_generation_records,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/knowledge_eval.jsonl"),
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--responses-input", type=Path)
    parser.add_argument("--responses-output", type=Path)
    parser.add_argument("--report-output", type=Path)
    parser.add_argument("--required-threshold", type=float, default=0.62)
    parser.add_argument("--forbidden-threshold", type=float, default=0.9)
    args = parser.parse_args()

    samples = load_evaluation_dataset(args.dataset)
    if args.split != "all":
        samples = [sample for sample in samples if sample.split == args.split]
    suffix = "" if args.split == "all" else f"-{args.split}"
    responses_output = args.responses_output or Path(
        f"artifacts/day10/generation-responses{suffix}.jsonl"
    )
    report_output = args.report_output or Path(
        f"artifacts/day10/generation-evaluation{suffix}.json"
    )

    if args.responses_input is not None:
        records = _load_records(args.responses_input)
    else:
        records = _collect_records(
            samples,
            responses_output,
            base_url=args.base_url,
            timeout=args.timeout,
        )

    report = {
        "dataset": str(args.dataset),
        "split": args.split,
        "scoring_method": "deterministic_normalized_fuzzy_match_v1",
        **score_generation_records(
            samples,
            records,
            required_threshold=args.required_threshold,
            forbidden_threshold=args.forbidden_threshold,
        ),
    }
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        key: report[key]
        for key in (
            "dataset",
            "split",
            "scoring_method",
            "sample_count",
            "answerable_count",
            "abstention_count",
            "report_count",
            "metrics",
        )
    }
    summary["responses"] = str(
        args.responses_input or responses_output
    )
    summary["report"] = str(report_output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _request_sample(
    sample: EvaluationSample,
    *,
    base_url: str,
    timeout: float,
) -> GenerationRecord:
    endpoint, payload = build_generation_request(sample)
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    status_code = 0
    response: dict[str, Any] | None = None
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as result:
            status_code = result.status
            decoded = json.loads(result.read())
            if isinstance(decoded, dict):
                response = decoded
            else:
                error = "response body was not a JSON object"
    except urllib.error.HTTPError as exc:
        status_code = exc.code
        error = exc.read().decode("utf-8", errors="replace")
    except (OSError, ValueError) as exc:
        error = str(exc)
    latency_ms = (time.perf_counter() - started) * 1000
    print(f"{sample.id}: HTTP {status_code} ({latency_ms:.2f} ms)")
    return GenerationRecord(
        sample_id=sample.id,
        endpoint=endpoint,
        request=payload,
        status_code=status_code,
        response=response,
        error=error,
        client_latency_ms=round(latency_ms, 2),
    )


def _load_records(path: Path) -> list[GenerationRecord]:
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            records.append(GenerationRecord.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(
                f"invalid generation record on line {line_number}"
            ) from exc
    return records


def _collect_records(
    samples: list[EvaluationSample],
    path: Path,
    *,
    base_url: str,
    timeout: float,
) -> list[GenerationRecord]:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with path.open("w", encoding="utf-8") as output:
        for sample in samples:
            record = _request_sample(
                sample,
                base_url=base_url,
                timeout=timeout,
            )
            records.append(record)
            output.write(record.model_dump_json() + "\n")
            output.flush()
    return records


if __name__ == "__main__":
    raise SystemExit(main())
